"""Behavioural feature panel and default flags built from monthly statements.

Only observable account behaviour is used. The latent ``true_segment`` label from the
generator is deliberately excluded so the PD model does not "see" the answer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ccportfolio.generator import Portfolio

FEATURES: tuple[str, ...] = (
    "utilisation",
    "util_change_3m",
    "pay_ratio_3m",
    "revolve_share_6m",
    "dpd_30",
    "dpd_60",
    "max_cycles_6m",
    "missed_count_12m",
    "log_limit",
    "log_income",
    "bureau_score",
    "log_mob",
)


def build_panel(p: Portfolio, default_cycles: int = 3, outcome_window: int = 12) -> pd.DataFrame:
    """Build an account-month panel with model features and forward default flags.

    Args:
        p: Portfolio.
        default_cycles: Missed cycles that define default (3 = 90 DPD).
        outcome_window: Months ahead over which default is observed.

    Returns:
        Panel sorted by ``account_id`` and ``month_index`` with the columns in
        :data:`FEATURES` plus ``cycles``, ``default_next_12m`` and ``outcome_observable``.
    """
    s = p.monthly_statements.sort_values(["account_id", "month_index"]).reset_index(drop=True)
    acc = p.accounts[["account_id", "customer_id", "open_month_index", "product_tier", "apr"]]
    cust = p.customers[["customer_id", "annual_income_inr", "bureau_score_at_onboarding", "city_tier"]]
    s = s.merge(acc, on="account_id", how="left").merge(cust, on="customer_id", how="left")

    g = s.groupby("account_id", sort=False)
    s["cycles"] = (s["dpd_days"] // 30).astype(int)
    has_due = s["opening_balance"] > 0
    s["pay_ratio"] = np.where(has_due, (s["payment"] / s["opening_balance"].where(has_due, 1.0)).clip(0, 1), 1.0)
    s["revolve"] = (has_due & (s["payment"] < s["opening_balance"] - 0.005)).astype(float)
    s["missed"] = (s["payment_type"] == "missed").astype(float)

    s["utilisation"] = s["utilisation"].clip(0, 1.5)
    s["util_change_3m"] = (s["utilisation"] - g["utilisation"].shift(3)).fillna(0.0)
    g = s.groupby("account_id", sort=False)

    def _roll(col: str, window: int, how: str) -> np.ndarray:
        r = getattr(g[col].rolling(window, min_periods=1), how)()
        return r.reset_index(level=0, drop=True).sort_index().to_numpy()

    s["pay_ratio_3m"] = _roll("pay_ratio", 3, "mean")
    s["revolve_share_6m"] = _roll("revolve", 6, "mean")
    s["max_cycles_6m"] = _roll("cycles", 6, "max")
    s["missed_count_12m"] = _roll("missed", 12, "sum")
    s["dpd_30"] = (s["cycles"] == 1).astype(float)
    s["dpd_60"] = (s["cycles"] == 2).astype(float)
    s["log_limit"] = np.log(s["credit_limit"])
    s["log_income"] = np.log(s["annual_income_inr"])
    s["bureau_score"] = s["bureau_score_at_onboarding"] / 100.0
    s["log_mob"] = np.log1p(np.maximum(s["month_index"] - s["open_month_index"], 0))

    # Forward-looking default flag: reaches `default_cycles` within the next window.
    future_max = pd.Series(np.zeros(len(s)), index=s.index)
    for k in range(1, outcome_window + 1):
        future_max = np.maximum(future_max, g["cycles"].shift(-k).fillna(0))
    s["default_next_12m"] = (future_max >= default_cycles).astype(int)
    last_month = int(p.monthly_statements["month_index"].max())
    # A full outcome window is required; censored windows would bias the default rate down.
    s["outcome_observable"] = s["month_index"] + outcome_window <= last_month
    return s
