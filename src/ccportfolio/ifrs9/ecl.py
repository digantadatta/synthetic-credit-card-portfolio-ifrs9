"""Expected credit loss calculation and the end-to-end IFRS 9 pipeline.

For an exposure with cumulative PD curve ``C(m)`` (``C(0) = 0``), LGD, EAD and monthly
effective interest rate ``r``:

    ECL = sum_{m=1..H} [C(m) - C(m-1)] * LGD * EAD / (1 + r) ** m

with ``H = 12`` months for Stage 1 and the behavioural lifetime for Stage 2. Stage 3
exposures are already in default, so ``ECL = LGD * EAD``. The reported ECL is the
probability-weighted average across forward-looking macro scenarios.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ccportfolio.config import Config
from ccportfolio.generator import Portfolio
from ccportfolio.ifrs9.features import build_panel
from ccportfolio.ifrs9.pd_model import (
    PDModel,
    account_pd_curves,
    cumulative_default_curve,
    fit_pd_model,
    roll_rate_matrix,
)
from ccportfolio.ifrs9.risk_parameters import estimate_ccf, estimate_lgd, exposure_at_default
from ccportfolio.ifrs9.scenarios import Scenario, load_scenarios, probability_weighted, shift_pd
from ccportfolio.ifrs9.staging import assign_stage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------
# Core maths
# ---------------------------------------------------------------------------------


def marginal_pd(cum_pd: np.ndarray) -> np.ndarray:
    """Convert cumulative PDs (last axis = months 1..H) into marginal monthly PDs."""
    cum = np.asarray(cum_pd, dtype=float)
    prev = np.concatenate([np.zeros(cum.shape[:-1] + (1,)), cum[..., :-1]], axis=-1)
    return np.maximum(cum - prev, 0.0)


def discounted_ecl(
    marginal: np.ndarray, lgd: np.ndarray | float, ead: np.ndarray | float, monthly_rate: np.ndarray | float
) -> np.ndarray:
    """Discounted ECL: ``sum_m mPD_m * LGD * EAD / (1 + r) ** m``.

    Args:
        marginal: Marginal PDs, shape ``(n, H)`` or ``(H,)``.
        lgd: LGD per exposure (scalar or shape ``(n,)``).
        ead: EAD per exposure (scalar or shape ``(n,)``).
        monthly_rate: Monthly discount rate per exposure (scalar or shape ``(n,)``).
    """
    mpd = np.atleast_2d(np.asarray(marginal, dtype=float))
    h = mpd.shape[1]
    r = np.asarray(monthly_rate, dtype=float).reshape(-1, 1)
    df = (1.0 + r) ** -np.arange(1, h + 1)[None, :]
    ecl = (mpd * df).sum(axis=1) * np.asarray(lgd, dtype=float).reshape(-1) * np.asarray(ead, dtype=float).reshape(-1)
    return ecl if np.ndim(marginal) > 1 else ecl[0]


def stage_ecl(
    stage: np.ndarray,
    cum_pd: np.ndarray,
    lgd: np.ndarray,
    ead: np.ndarray,
    monthly_rate: np.ndarray,
    horizon_12m: int = 12,
) -> np.ndarray:
    """ECL per exposure given its stage (12-month, lifetime or credit-impaired)."""
    stage = np.asarray(stage)
    mpd = marginal_pd(cum_pd)
    ecl_12m = discounted_ecl(mpd[:, :horizon_12m], lgd, ead, monthly_rate)
    ecl_life = discounted_ecl(mpd, lgd, ead, monthly_rate)
    ecl_s3 = np.asarray(lgd, dtype=float) * np.asarray(ead, dtype=float)
    return np.select([stage == 1, stage == 2], [ecl_12m, ecl_life], default=ecl_s3)


# ---------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------


@dataclass
class EclResult:
    """All outputs of an IFRS 9 run."""

    accounts: pd.DataFrame
    summary_by_stage: pd.DataFrame
    summary_by_segment: dict[str, pd.DataFrame]
    scenario_summary: pd.DataFrame
    migration_counts: pd.DataFrame
    migration_pct: pd.DataFrame
    roll_rates: pd.DataFrame
    pd_term_structure: pd.DataFrame
    lgd_table: pd.DataFrame
    ccf_table: pd.DataFrame
    pd_metrics: dict[str, float]
    pd_coefficients: pd.DataFrame
    portfolio_trend: pd.DataFrame
    info: dict = field(default_factory=dict)


def _stage_snapshot(
    panel: pd.DataFrame, model: PDModel, month: int, pd_orig: pd.Series, cfg: Config
) -> pd.DataFrame:
    """Score and stage every live account at ``month``."""
    sic = cfg["ifrs9"]["sicr"]
    snap = panel[(panel["month_index"] == month) & (panel["account_status"] == "active")].copy()
    snap["pd_12m"] = model.predict(snap)
    snap["pd_12m_origination"] = snap["account_id"].map(pd_orig).to_numpy()
    snap.loc[snap["cycles"] >= 3, "pd_12m"] = 1.0
    stage, reason = assign_stage(
        snap["dpd_days"].to_numpy(),
        snap["pd_12m"].to_numpy(),
        snap["pd_12m_origination"].to_numpy(),
        dpd_backstop=int(sic["dpd_backstop"]),
        default_dpd=int(cfg["ifrs9"]["default_dpd"]),
        pd_ratio_threshold=float(sic["pd_ratio_threshold"]),
        pd_abs_threshold=float(sic["pd_abs_threshold"]),
    )
    snap["stage"] = stage
    snap["stage_reason"] = reason
    return snap


def migration_matrix(
    before: pd.DataFrame, after: pd.DataFrame, written_off_ids: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage migration between two snapshots (rows: from, columns: to)."""
    b = before[["account_id", "stage"]].rename(columns={"stage": "from"})
    a = after[["account_id", "stage"]].rename(columns={"stage": "to"})
    m = b.merge(a, on="account_id", how="left")
    m["to"] = m["to"].map({1: "Stage 1", 2: "Stage 2", 3: "Stage 3"})
    m.loc[m["to"].isna() & m["account_id"].isin(written_off_ids), "to"] = "Written off"
    m["to"] = m["to"].fillna("Other exit")
    m["from"] = m["from"].map({1: "Stage 1", 2: "Stage 2", 3: "Stage 3"})
    cols = ["Stage 1", "Stage 2", "Stage 3", "Written off"]
    if (m["to"] == "Other exit").any():
        cols.append("Other exit")
    counts = pd.crosstab(m["from"], m["to"]).reindex(
        index=["Stage 1", "Stage 2", "Stage 3"], columns=cols, fill_value=0
    )
    pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    return counts, pct


def _summarise(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by)
    out = pd.DataFrame(
        {
            "accounts": g.size(),
            "drawn_balance": g["drawn_balance"].sum(),
            "ead": g["ead"].sum(),
            "ecl": g["ecl_weighted"].sum(),
        }
    )
    out["coverage_pct"] = 100 * out["ecl"] / out["drawn_balance"].replace(0, np.nan)
    out["share_of_ecl_pct"] = 100 * out["ecl"] / out["ecl"].sum()
    total = pd.DataFrame(
        {
            "accounts": [out["accounts"].sum()],
            "drawn_balance": [out["drawn_balance"].sum()],
            "ead": [out["ead"].sum()],
            "ecl": [out["ecl"].sum()],
        },
        index=["Total"],
    )
    total["coverage_pct"] = 100 * total["ecl"] / total["drawn_balance"]
    total["share_of_ecl_pct"] = 100.0
    out.index = out.index.astype(str)
    res = pd.concat([out, total])
    res.index.name = by
    return res


def run_ecl(p: Portfolio, cfg: Config) -> EclResult:
    """Run the full IFRS 9 pipeline on a generated portfolio.

    Steps: feature panel -> PD scorecard -> roll-rate term structure -> staging ->
    LGD / CCF -> scenario-weighted ECL -> summaries and migration matrix.
    """
    icfg = cfg["ifrs9"]
    window = int(icfg["pd_model"]["outcome_window"])
    horizon = int(icfg["lifetime_months"])
    panel = build_panel(p, outcome_window=window)
    last = int(panel["month_index"].max())
    if last + 1 < window + 2:
        raise ValueError(f"need at least {window + 2} months of history for the PD model")

    model = fit_pd_model(
        panel,
        seed=int(cfg["seed"]),
        test_size=float(icfg["pd_model"]["test_size"]),
        c=float(icfg["pd_model"]["regularisation_c"]),
    )
    panel["pd_12m_model"] = model.predict(panel)
    first_rows = panel.groupby("account_id").head(1)
    pd_orig = first_rows.set_index("account_id")["pd_12m_model"]

    roll = roll_rate_matrix(panel)
    base_curve = cumulative_default_curve(roll, horizon)
    term = pd.DataFrame(base_curve.T, columns=list(roll.index[:-1]))
    term.index = pd.RangeIndex(1, horizon + 1, name="month")

    snap = _stage_snapshot(panel, model, last, pd_orig, cfg)
    lgd_tbl = estimate_lgd(p, panel, cfg)
    ccf_tbl = estimate_ccf(panel, cfg)
    snap["lgd"] = snap["product_tier"].map(lgd_tbl.set_index("product_tier")["lgd"]).to_numpy()
    snap["ccf"] = snap["product_tier"].map(ccf_tbl.set_index("product_tier")["ccf"]).to_numpy()
    snap["drawn_balance"] = snap["closing_balance"].clip(lower=0)
    snap["undrawn_limit"] = (snap["credit_limit"] - snap["drawn_balance"]).clip(lower=0)
    snap["ead"] = exposure_at_default(
        snap["drawn_balance"].to_numpy(), snap["credit_limit"].to_numpy(), snap["ccf"].to_numpy(), snap["stage"].to_numpy()
    )
    snap["eir_monthly"] = snap["apr"] / 12.0

    start_state = np.minimum(snap["cycles"].to_numpy(), 2)
    pd12 = np.minimum(snap["pd_12m"].to_numpy(), 0.9999)
    cum = account_pd_curves(pd12, start_state, base_curve)
    snap["pd_lifetime"] = np.where(snap["stage"] == 3, 1.0, cum[:, -1])

    scenarios: list[Scenario] = load_scenarios(cfg)
    sens = float(icfg["pd_macro_sensitivity"])
    ecl_by_scen: dict[str, np.ndarray] = {}
    for sc in scenarios:
        cum_s = shift_pd(cum, sc.macro_z, sens)
        lgd_s = np.minimum(snap["lgd"].to_numpy() * sc.lgd_multiplier, 1.0)
        ecl_by_scen[sc.name] = stage_ecl(
            snap["stage"].to_numpy(), cum_s, lgd_s, snap["ead"].to_numpy(), snap["eir_monthly"].to_numpy()
        )
        snap[f"ecl_{sc.name}"] = ecl_by_scen[sc.name]
    snap["ecl_weighted"] = probability_weighted(ecl_by_scen, scenarios)

    keep = [
        "account_id", "customer_id", "product_tier", "city_tier", "true_segment", "credit_limit",
        "drawn_balance", "undrawn_limit", "dpd_days", "stage", "stage_reason", "pd_12m",
        "pd_12m_origination", "pd_lifetime", "lgd", "ccf", "ead", "eir_monthly",
    ] + [f"ecl_{s.name}" for s in scenarios] + ["ecl_weighted"]
    acc_out = snap[keep].reset_index(drop=True)

    by_stage = _summarise(acc_out.assign(stage=acc_out["stage"].map(lambda s: f"Stage {s}")), "stage")
    by_segment = {
        "product_tier": _summarise(acc_out, "product_tier"),
        "city_tier": _summarise(acc_out, "city_tier"),
        "true_segment": _summarise(acc_out, "true_segment"),
    }
    scen_rows = [
        {
            "scenario": s.name,
            "weight": s.weight,
            "macro_z": s.macro_z,
            "lgd_multiplier": s.lgd_multiplier,
            "ecl": float(ecl_by_scen[s.name].sum()),
        }
        for s in scenarios
    ]
    scen_rows.append(
        {"scenario": "probability_weighted", "weight": 1.0, "macro_z": np.nan, "lgd_multiplier": np.nan,
         "ecl": float(acc_out["ecl_weighted"].sum())}
    )
    scen_df = pd.DataFrame(scen_rows)
    scen_df["coverage_pct"] = 100 * scen_df["ecl"] / acc_out["drawn_balance"].sum()

    prior_month = max(last - 12, 0)
    before = _stage_snapshot(panel, model, prior_month, pd_orig, cfg)
    wo_ids = set(p.accounts.loc[p.accounts["account_status"] == "charged_off", "account_id"])
    mig_counts, mig_pct = migration_matrix(before, snap, wo_ids)

    s = p.monthly_statements
    trend = s.groupby("statement_month").agg(
        accounts=("account_id", "size"),
        purchases=("purchases", "sum"),
        closing_balance=("closing_balance", "sum"),
        credit_limit=("credit_limit", "sum"),
        dpd30_rate=("dpd_days", lambda x: float((x >= 30).mean())),
        dpd90_rate=("dpd_days", lambda x: float((x >= 90).mean())),
    )
    trend = trend.join(p.macro.set_index("statement_month")["macro_factor"])

    info = {
        "reporting_month": str(pd.Timestamp(snap["statement_month"].iloc[0]).to_period("M")),
        "comparison_month": str(pd.Timestamp(before["statement_month"].iloc[0]).to_period("M")),
        "lifetime_months": horizon,
        "n_accounts_in_scope": len(acc_out),
    }
    logger.info(
        "ECL %.0f on drawn %.0f (coverage %.2f%%)",
        acc_out["ecl_weighted"].sum(),
        acc_out["drawn_balance"].sum(),
        100 * acc_out["ecl_weighted"].sum() / acc_out["drawn_balance"].sum(),
    )
    return EclResult(
        accounts=acc_out,
        summary_by_stage=by_stage,
        summary_by_segment=by_segment,
        scenario_summary=scen_df,
        migration_counts=mig_counts,
        migration_pct=mig_pct,
        roll_rates=roll,
        pd_term_structure=term,
        lgd_table=lgd_tbl,
        ccf_table=ccf_tbl,
        pd_metrics=model.metrics,
        pd_coefficients=model.coefficients,
        portfolio_trend=trend,
        info=info,
    )
