"""Loss given default (LGD) and exposure at default (EAD / CCF).

Both parameters blend observed data with configured priors using a simple
credibility weight ``z = n / (n + k)``, so thin segments fall back to assumptions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ccportfolio.config import Config
from ccportfolio.generator import Portfolio


def credibility_blend(observed: float, prior: float, n: int, k: float) -> float:
    """Blend an observed rate with a prior using ``z = n / (n + k)``."""
    if n <= 0 or not np.isfinite(observed):
        return float(prior)
    z = n / (n + k)
    return float(z * observed + (1 - z) * prior)


def cure_outcomes(panel: pd.DataFrame, default_cycles: int = 3, chargeoff_cycles: int = 6) -> pd.DataFrame:
    """Resolve each entry into default (90 DPD) as ``cured`` or ``written_off``.

    Episodes still unresolved at the end of the window are dropped (censored).
    """
    rows = []
    entries = panel[panel["cycles"] == default_cycles]
    by_acc = {a: g for a, g in panel[panel["account_id"].isin(entries["account_id"])].groupby("account_id")}
    for _, e in entries.iterrows():
        g = by_acc[e["account_id"]]
        after = g[g["month_index"] > e["month_index"]]
        cured = after[after["cycles"] == 0]["month_index"]
        wo = after[after["cycles"] >= chargeoff_cycles]["month_index"]
        first_cure = cured.min() if len(cured) else np.inf
        first_wo = wo.min() if len(wo) else np.inf
        if np.isfinite(first_cure) or np.isfinite(first_wo):
            rows.append(
                {
                    "account_id": e["account_id"],
                    "product_tier": e["product_tier"],
                    "default_month": int(e["month_index"]),
                    "outcome": "cured" if first_cure < first_wo else "written_off",
                }
            )
    return pd.DataFrame(rows, columns=["account_id", "product_tier", "default_month", "outcome"])


def estimate_lgd(p: Portfolio, panel: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Segment (product-tier) LGD.

    ``LGD = max(floor, (1 - cure_rate) * (1 - RR / (1 + r) ** lag))`` where ``RR`` is the
    credibility-blended recovery rate on written-off balances, ``cure_rate`` the
    blended share of defaulted accounts that return to current, ``r`` the monthly
    contractual rate (EIR proxy) and ``lag`` the average recovery lag.
    """
    lcfg = cfg["ifrs9"]["lgd"]
    k = float(lcfg["credibility_k"])
    lag = float(lcfg["recovery_lag_months"])
    acc = p.accounts
    co = acc[acc["account_status"] == "charged_off"]
    cures = cure_outcomes(panel, chargeoff_cycles=int(cfg["generator"]["chargeoff_cycles"]))

    rows = []
    for prod in cfg["generator"]["products"]:
        sub = co[co["product_tier"] == prod]
        n_co = len(sub)
        obs_rr = sub["recovery_amount"].sum() / sub["chargeoff_amount"].sum() if n_co else np.nan
        rr = credibility_blend(obs_rr, lcfg["assumed_recovery_rate"][prod], n_co, k)
        c_sub = cures[cures["product_tier"] == prod]
        obs_cure = (c_sub["outcome"] == "cured").mean() if len(c_sub) else np.nan
        cure = credibility_blend(obs_cure, lcfg["assumed_cure_rate"], len(c_sub), k)
        r = cfg["generator"]["products"][prod]["apr"] / 12.0
        rr_disc = rr / (1 + r) ** lag
        lgd = max(float(lcfg["floor"]), (1 - cure) * (1 - rr_disc))
        rows.append(
            {
                "product_tier": prod,
                "n_writeoffs": n_co,
                "observed_recovery_rate": obs_rr,
                "blended_recovery_rate": rr,
                "discounted_recovery_rate": rr_disc,
                "n_resolved_defaults": len(c_sub),
                "observed_cure_rate": obs_cure,
                "blended_cure_rate": cure,
                "lgd": lgd,
            }
        )
    return pd.DataFrame(rows)


def estimate_ccf(panel: pd.DataFrame, cfg: Config, lookback: int = 12) -> pd.DataFrame:
    """Credit conversion factor on the undrawn limit, by product tier.

    Observed CCF for an account defaulting at month ``d`` is
    ``(balance_d - balance_{d-lookback}) / (limit - balance_{d-lookback})``, clipped
    to ``[0, 1]``; it is blended with the configured CCF by credibility.
    """
    k = float(cfg["ifrs9"]["lgd"]["credibility_k"])
    entries = panel[panel["cycles"] == 3][["account_id", "month_index", "closing_balance", "product_tier"]]
    ref = panel[["account_id", "month_index", "closing_balance", "credit_limit"]].copy()
    ref["month_index"] = ref["month_index"] + lookback
    m = entries.merge(ref, on=["account_id", "month_index"], suffixes=("", "_ref"))
    headroom = m["credit_limit"] - m["closing_balance_ref"]
    m = m[headroom > 0.05 * m["credit_limit"]]
    m["ccf"] = ((m["closing_balance"] - m["closing_balance_ref"]) / headroom[m.index]).clip(0, 1)
    rows = []
    for prod, prior in cfg["ifrs9"]["ccf"].items():
        sub = m[m["product_tier"] == prod]
        obs = float(sub["ccf"].mean()) if len(sub) else np.nan
        rows.append(
            {
                "product_tier": prod,
                "n_observations": len(sub),
                "observed_ccf": obs,
                "assumed_ccf": prior,
                "ccf": credibility_blend(obs, prior, len(sub), k),
            }
        )
    return pd.DataFrame(rows)


def exposure_at_default(
    drawn: np.ndarray, limit: np.ndarray, ccf: np.ndarray, stage: np.ndarray
) -> np.ndarray:
    """EAD = drawn + CCF x undrawn for Stage 1/2; drawn only for Stage 3 (card blocked)."""
    drawn = np.maximum(np.asarray(drawn, dtype=float), 0.0)
    undrawn = np.maximum(np.asarray(limit, dtype=float) - drawn, 0.0)
    return np.where(np.asarray(stage) == 3, drawn, drawn + np.asarray(ccf, dtype=float) * undrawn)
