"""Synthetic portfolio generation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ccportfolio.config import Config
from ccportfolio.generator.customers import generate_accounts, generate_customers
from ccportfolio.generator.macro import generate_macro_path
from ccportfolio.generator.statements import simulate_statements

logger = logging.getLogger(__name__)

TABLES = ("customers", "accounts", "monthly_statements", "transactions_summary", "macro")


@dataclass
class Portfolio:
    """Container for all generated tables."""

    customers: pd.DataFrame
    accounts: pd.DataFrame
    monthly_statements: pd.DataFrame
    transactions_summary: pd.DataFrame
    macro: pd.DataFrame
    metadata: dict = field(default_factory=dict)

    def tables(self) -> dict[str, pd.DataFrame]:
        """Return the tables keyed by their canonical names."""
        return {name: getattr(self, name) for name in TABLES}


def generate_portfolio(cfg: Config) -> Portfolio:
    """Generate the full synthetic portfolio deterministically from ``cfg['seed']``.

    Each component draws from its own child seed (``numpy.random.SeedSequence.spawn``),
    so changing, for example, the macro parameters does not reshuffle customers.
    """
    seed = int(cfg["seed"])
    ss_customers, ss_accounts, ss_macro, ss_sim = np.random.SeedSequence(seed).spawn(4)

    customers = generate_customers(cfg, np.random.default_rng(ss_customers))
    accounts = generate_accounts(customers, cfg, np.random.default_rng(ss_accounts))
    macro = generate_macro_path(cfg, np.random.default_rng(ss_macro))
    sim = simulate_statements(accounts, macro, cfg, np.random.default_rng(ss_sim))

    start = pd.Period(cfg["generator"]["start_month"], freq="M")
    co = sim.chargeoffs.copy()
    co["chargeoff_month"] = pd.to_datetime([(start + int(k)).to_timestamp() for k in co["chargeoff_month_index"]])
    accounts = accounts.merge(
        co[["account_id", "chargeoff_month", "chargeoff_amount", "recovery_amount"]],
        on="account_id",
        how="left",
    )
    accounts["account_status"] = np.where(accounts["chargeoff_month"].notna(), "charged_off", "active")
    accounts["chargeoff_amount"] = accounts["chargeoff_amount"].fillna(0.0)
    accounts["recovery_amount"] = accounts["recovery_amount"].fillna(0.0)

    onboarding = accounts.groupby("customer_id")["open_month"].min().rename("onboarding_month")
    customers = customers.merge(onboarding, left_on="customer_id", right_index=True, how="left")

    meta = {
        "seed": seed,
        "n_customers": len(customers),
        "n_accounts": len(accounts),
        "n_months": int(cfg["generator"]["n_months"]),
        "start_month": str(start),
        "end_month": str(start + int(cfg["generator"]["n_months"]) - 1),
    }
    logger.info("Generated portfolio: %s", meta)
    return Portfolio(
        customers=customers,
        accounts=accounts,
        monthly_statements=sim.statements,
        transactions_summary=sim.transactions,
        macro=macro,
        metadata=meta,
    )


__all__ = ["Portfolio", "TABLES", "generate_portfolio"]
