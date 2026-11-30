"""Charts and the Markdown ECL report."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ccportfolio.ifrs9.ecl import EclResult  # noqa: E402

logger = logging.getLogger(__name__)

CRORE = 1e7
_BLUE, _ORANGE, _GREY, _RED = "#2F6690", "#D9822B", "#9AA5B1", "#B23A48"
_STAGE_COLORS = {"Stage 1": "#3A7D44", "Stage 2": "#D9822B", "Stage 3": "#B23A48"}


def md_table(df: pd.DataFrame, formats: dict[str, str] | None = None, index: bool = True) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table."""
    formats = formats or {}
    frame = df.rename_axis(df.index.name or "").reset_index() if index else df
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    sep = "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(frame[c]) else "---" for c in frame.columns) + "|"
    rows = []
    for _, r in frame.iterrows():
        cells = []
        for c in frame.columns:
            v = r[c]
            if isinstance(v, float) and np.isnan(v):
                cells.append("-")
            elif c in formats:
                cells.append(format(v, formats[c]))
            elif isinstance(v, float):
                cells.append(f"{v:,.2f}")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def _crore_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ("drawn_balance", "ead", "ecl"):
        out[c] = out[c] / CRORE
    return out.rename(
        columns={
            "drawn_balance": "Drawn (INR cr)",
            "ead": "EAD (INR cr)",
            "ecl": "ECL (INR cr)",
            "coverage_pct": "Coverage %",
            "share_of_ecl_pct": "Share of ECL %",
            "accounts": "Accounts",
        }
    )


_SUMMARY_FMT = {
    "Accounts": ",.0f",
    "Drawn (INR cr)": ",.2f",
    "EAD (INR cr)": ",.2f",
    "ECL (INR cr)": ",.2f",
    "Coverage %": ".2f",
    "Share of ECL %": ".1f",
}


def plot_portfolio_trends(trend: pd.DataFrame, path: Path) -> Path:
    """Monthly spend (festival months highlighted), 30+ DPD rate and macro factor."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=110)
    months = pd.to_datetime(trend.index)
    labels = [m.strftime("%b-%y") for m in months]
    colors = [_ORANGE if m.month in (10, 11) else _BLUE for m in months]
    ax1.bar(range(len(trend)), trend["purchases"] / CRORE, color=colors)
    ax1.set_title("Monthly card spend (orange = Oct-Nov festival season)", fontsize=9)
    ax1.set_ylabel("INR crore")
    step = max(1, len(labels) // 8)
    ax1.set_xticks(range(0, len(labels), step), labels[::step], fontsize=7, rotation=45)

    ax2.plot(range(len(trend)), 100 * trend["dpd30_rate"], color=_RED, marker="o", ms=3, label="30+ DPD rate")
    ax2.plot(range(len(trend)), 100 * trend["dpd90_rate"], color=_GREY, marker="o", ms=3, label="90+ DPD rate")
    ax2.set_ylabel("% of live accounts")
    ax2.set_xticks(range(0, len(labels), step), labels[::step], fontsize=7, rotation=45)
    ax3 = ax2.twinx()
    ax3.fill_between(range(len(trend)), trend["macro_factor"], color=_BLUE, alpha=0.12, label="macro stress")
    ax3.set_ylabel("macro stress factor", fontsize=8)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left", frameon=False)
    ax2.set_title("Delinquency vs macro stress", fontsize=9)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_ecl_by_stage(summary: pd.DataFrame, path: Path) -> Path:
    """Drawn balance vs ECL by stage, and coverage ratio by stage."""
    s = summary.drop(index="Total")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=110)
    x = np.arange(len(s))
    colors = [_STAGE_COLORS.get(i, _GREY) for i in s.index]
    ax1.bar(x - 0.2, s["drawn_balance"] / CRORE, width=0.4, color=_GREY, label="Drawn balance")
    ax1.bar(x + 0.2, s["ecl"] / CRORE, width=0.4, color=colors, label="ECL")
    ax1.set_xticks(x, s.index)
    ax1.set_ylabel("INR crore")
    ax1.set_title("Drawn balance and probability-weighted ECL", fontsize=9)
    ax1.legend(fontsize=8, frameon=False)
    bars = ax2.bar(x, s["coverage_pct"], color=colors)
    for b, v in zip(bars, s["coverage_pct"], strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x, s.index)
    ax2.set_ylabel("ECL / drawn balance (%)")
    ax2.set_title("Coverage ratio by stage", fontsize=9)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_pd_term_structure(term: pd.DataFrame, path: Path) -> Path:
    """Cumulative default probability by starting delinquency state."""
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=110)
    for col, color in zip(term.columns, [_BLUE, _ORANGE, _RED], strict=False):
        ax.plot(term.index, 100 * term[col], label=f"start: {col}", color=color)
    ax.set_xlabel("months ahead")
    ax.set_ylabel("cumulative PD (%)")
    ax.set_title("Roll-rate PD term structure", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def write_outputs(result: EclResult, out_dir: str | Path) -> dict[str, Path]:
    """Write tables (CSV/Parquet), charts and ``ecl_report.md`` to ``out_dir``."""
    out = Path(out_dir)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    result.accounts.to_parquet(out / "ecl_account_level.parquet", index=False)
    paths["account_level"] = out / "ecl_account_level.parquet"
    tables = {
        "ecl_summary_by_stage": result.summary_by_stage,
        "ecl_scenarios": result.scenario_summary.set_index("scenario"),
        "stage_migration_counts": result.migration_counts,
        "stage_migration_pct": result.migration_pct,
        "roll_rate_matrix": result.roll_rates,
        "pd_term_structure": result.pd_term_structure,
        "lgd_by_product": result.lgd_table.set_index("product_tier"),
        "ccf_by_product": result.ccf_table.set_index("product_tier"),
        "pd_model_coefficients": result.pd_coefficients.set_index("feature"),
    }
    for seg, df in result.summary_by_segment.items():
        tables[f"ecl_summary_by_{seg}"] = df
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv")
        paths[name] = out / f"{name}.csv"

    paths["fig_trends"] = plot_portfolio_trends(result.portfolio_trend, fig_dir / "portfolio_trends.png")
    paths["fig_stage"] = plot_ecl_by_stage(result.summary_by_stage, fig_dir / "ecl_by_stage.png")
    paths["fig_term"] = plot_pd_term_structure(result.pd_term_structure, fig_dir / "pd_term_structure.png")

    report = render_report(result)
    (out / "ecl_report.md").write_text(report, encoding="utf-8")
    paths["report"] = out / "ecl_report.md"
    logger.info("Wrote ECL outputs to %s", out)
    return paths


def render_report(r: EclResult) -> str:
    """Render the Markdown ECL report."""
    tot = r.summary_by_stage.loc["Total"]
    m = r.pd_metrics
    scen = r.scenario_summary.copy()
    scen["ecl"] = scen["ecl"] / CRORE
    scen = scen.rename(columns={"ecl": "ECL (INR cr)", "coverage_pct": "Coverage %"})
    pct = (100 * r.migration_pct).round(1)
    lgd = r.lgd_table[["product_tier", "n_writeoffs", "blended_recovery_rate", "n_resolved_defaults", "blended_cure_rate", "lgd"]]
    ccf = r.ccf_table
    roll = (100 * r.roll_rates).round(2)

    lines = [
        "# IFRS 9 ECL report (synthetic portfolio)",
        "",
        "> Synthetic data for demonstration only. Not for regulatory, accounting or credit decisions.",
        "",
        f"* Reporting month: **{r.info['reporting_month']}** (migration compared with {r.info['comparison_month']})",
        f"* Accounts in scope: **{int(tot['accounts']):,}**",
        f"* Drawn balance: **INR {tot['drawn_balance'] / CRORE:,.2f} cr**, EAD: **INR {tot['ead'] / CRORE:,.2f} cr**",
        f"* Probability-weighted ECL: **INR {tot['ecl'] / CRORE:,.2f} cr** (coverage **{tot['coverage_pct']:.2f}%** of drawn balance)",
        f"* Lifetime horizon for Stage 2: {r.info['lifetime_months']} months",
        "",
        "## ECL by stage",
        "",
        md_table(_crore_table(r.summary_by_stage), _SUMMARY_FMT),
        "",
        "![ECL by stage](figures/ecl_by_stage.png)",
        "",
        "## Scenarios",
        "",
        md_table(scen, {"weight": ".2f", "macro_z": ".1f", "lgd_multiplier": ".2f", "ECL (INR cr)": ",.2f", "Coverage %": ".2f"}, index=False),
        "",
        "## ECL by product tier",
        "",
        md_table(_crore_table(r.summary_by_segment["product_tier"]), _SUMMARY_FMT),
        "",
        "## ECL by city tier",
        "",
        md_table(_crore_table(r.summary_by_segment["city_tier"]), _SUMMARY_FMT),
        "",
        "## ECL by latent behaviour segment (ground truth, not a model input)",
        "",
        md_table(_crore_table(r.summary_by_segment["true_segment"]), _SUMMARY_FMT),
        "",
        "## Stage migration (% of opening stage, 12 months)",
        "",
        md_table(pct, {c: ".1f" for c in pct.columns}),
        "",
        "Counts:",
        "",
        md_table(r.migration_counts, {c: ",.0f" for c in r.migration_counts.columns}),
        "",
        "## PD model (12-month behavioural scorecard)",
        "",
        f"* Development rows: {int(m['dev_rows']):,} account-months from {int(m['dev_accounts']):,} accounts",
        f"* 12-month default rate: {100 * m['default_rate']:.2f}%",
        f"* AUC train / test: {m['auc_train']:.3f} / {m['auc_test']:.3f} (Gini test {m['gini_test']:.3f})",
        f"* Mean predicted PD vs observed default rate (test): {100 * m['mean_pd_test']:.2f}% vs {100 * m['observed_dr_test']:.2f}%",
        "",
        md_table(r.pd_coefficients, {"coefficient": "+.3f"}, index=False),
        "",
        "## Monthly roll-rate matrix (%)",
        "",
        md_table(roll, {c: ".2f" for c in roll.columns}),
        "",
        "![PD term structure](figures/pd_term_structure.png)",
        "",
        "## LGD by product tier",
        "",
        md_table(lgd, {"n_writeoffs": ",.0f", "n_resolved_defaults": ",.0f", "blended_recovery_rate": ".3f", "blended_cure_rate": ".3f", "lgd": ".3f"}, index=False),
        "",
        "## CCF by product tier",
        "",
        md_table(ccf, {"n_observations": ",.0f", "observed_ccf": ".3f", "assumed_ccf": ".2f", "ccf": ".3f"}, index=False),
        "",
        "## Portfolio trends",
        "",
        "![Portfolio trends](figures/portfolio_trends.png)",
        "",
    ]
    return "\n".join(lines)
