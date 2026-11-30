"""Customer and account generation.

Customers carry demographics (age, city tier, occupation, income band) and a latent
behaviour segment. Accounts carry the card product, credit limit and open date.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ccportfolio.config import Config

logger = logging.getLogger(__name__)


def _income_band(income: np.ndarray, bands: list[list]) -> np.ndarray:
    """Map annual income to a configured band label."""
    lowers = np.array([b[0] for b in bands], dtype=float)
    labels = np.array([b[1] for b in bands], dtype=object)
    idx = np.searchsorted(lowers, income, side="right") - 1
    return labels[np.clip(idx, 0, len(labels) - 1)]


def _synthetic_names(n: int, seed: int) -> list[str] | None:
    """Return Faker en_IN names if Faker is installed, otherwise ``None``."""
    try:
        from faker import Faker  # type: ignore[import-not-found]
    except ImportError:
        logger.warning("synthetic_names=true but Faker is not installed; skipping names")
        return None
    fake = Faker("en_IN")
    Faker.seed(seed)
    return [fake.name() for _ in range(n)]


def generate_customers(cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    """Generate the customer table.

    Args:
        cfg: Validated configuration.
        rng: Random generator dedicated to customers.

    Returns:
        DataFrame with one row per customer.
    """
    gen = cfg["generator"]
    n = int(gen["n_customers"])

    tier_names = list(gen["city_tiers"])
    tier_p = np.array([gen["city_tiers"][t]["share"] for t in tier_names])
    tier_idx = rng.choice(len(tier_names), size=n, p=tier_p)
    city = np.empty(n, dtype=object)
    income_mult = np.empty(n)
    for i, tname in enumerate(tier_names):
        mask = tier_idx == i
        cities = gen["city_tiers"][tname]["cities"]
        city[mask] = rng.choice(cities, size=int(mask.sum()))
        income_mult[mask] = gen["city_tiers"][tname]["income_multiplier"]

    occ_names = list(gen["occupations"])
    occ_p = np.array([gen["occupations"][o]["share"] for o in occ_names])
    occ_idx = rng.choice(len(occ_names), size=n, p=occ_p)
    occupation = np.array(occ_names, dtype=object)[occ_idx]
    median_income = np.array([gen["occupations"][o]["median_income"] for o in occ_names])[occ_idx]
    risk_shift = np.array([gen["occupations"][o]["risk_shift"] for o in occ_names])[occ_idx]

    age = np.clip(21 + rng.gamma(shape=4.0, scale=4.5, size=n), 21, 68).astype(int)
    retired = occupation == "retired"
    age[retired] = rng.integers(58, 73, size=int(retired.sum()))

    age_factor = 0.75 + 0.40 * np.exp(-(((age - 45) / 14.0) ** 2))
    income = median_income * income_mult * age_factor * rng.lognormal(0.0, 0.45, size=n)
    income = np.round(np.maximum(income, 180_000) / 1000.0) * 1000.0
    band = _income_band(income, gen["income_bands"])

    # Latent credit risk: drives behaviour segment and the onboarding bureau-style score.
    latent = (
        rng.standard_normal(n)
        + risk_shift
        + 0.35 * (age < 26)
        + 0.25 * (income < 500_000)
        - 0.20 * (income >= 2_500_000)
    )
    seg_names = list(gen["segments"])
    seg_cum = np.cumsum([gen["segments"][s]["share"] for s in seg_names])
    pct = (np.argsort(np.argsort(latent)) + 0.5) / n
    seg_idx = np.minimum(np.searchsorted(seg_cum, pct, side="right"), len(seg_names) - 1)
    segment = np.array(seg_names, dtype=object)[seg_idx]

    z = (latent - latent.mean()) / latent.std()
    score = np.clip(np.round(765 - 55 * z + rng.normal(0, 30, size=n)), 300, 900).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:07d}" for i in range(1, n + 1)],
            "age": age,
            "city": city,
            "city_tier": np.array(tier_names, dtype=object)[tier_idx],
            "occupation": occupation,
            "annual_income_inr": income,
            "income_band": band,
            "bureau_score_at_onboarding": score,
            "behaviour_segment": segment,
        }
    )
    if gen.get("synthetic_names"):
        names = _synthetic_names(n, int(cfg["seed"]))
        if names is not None:
            df.insert(1, "synthetic_name", names)
    return df


def generate_accounts(
    customers: pd.DataFrame, cfg: Config, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate card accounts (one or two per customer).

    Args:
        customers: Customer table from :func:`generate_customers`.
        cfg: Validated configuration.
        rng: Random generator dedicated to accounts.

    Returns:
        DataFrame with one row per card account.
    """
    gen = cfg["generator"]
    n_months = int(gen["n_months"])
    start = pd.Period(gen["start_month"], freq="M")

    n_cards = 1 + (rng.random(len(customers)) < gen["second_card_share"]).astype(int)
    cust = customers.loc[customers.index.repeat(n_cards)].reset_index(drop=True)
    card_no = cust.groupby("customer_id").cumcount().to_numpy()
    n = len(cust)

    products = gen["products"]
    product = np.empty(n, dtype=object)
    for band, mix in gen["product_mix_by_income_band"].items():
        mask = (cust["income_band"] == band).to_numpy()
        names = list(mix)
        product[mask] = rng.choice(names, size=int(mask.sum()), p=[mix[p] for p in names])

    lim_min = np.array([products[p]["limit_min"] for p in product], dtype=float)
    lim_max = np.array([products[p]["limit_max"] for p in product], dtype=float)
    raw_limit = cust["annual_income_inr"].to_numpy() * gen["limit_to_income"]
    raw_limit *= rng.lognormal(0.0, 0.30, size=n)
    limit = np.round(np.clip(raw_limit, lim_min, lim_max) / 1000.0) * 1000.0

    seasoned = rng.random(n) < gen["seasoned_share"]
    open_idx = np.where(
        seasoned,
        -rng.integers(6, 61, size=n),
        rng.integers(1, max(2, n_months - 5), size=n),
    )
    # A second card is opened after the first one.
    first_open = pd.Series(open_idx).groupby(cust["customer_id"]).transform("first").to_numpy()
    later = card_no > 0
    open_idx[later] = np.maximum(open_idx[later], first_open[later] + rng.integers(3, 25, size=int(later.sum())))
    open_idx = np.minimum(open_idx, n_months - 1)

    open_month = [(start + int(k)).to_timestamp() for k in open_idx]

    accounts = pd.DataFrame(
        {
            "account_id": [f"A{i:08d}" for i in range(1, n + 1)],
            "customer_id": cust["customer_id"].to_numpy(),
            "product_tier": product,
            "credit_limit": limit,
            "apr": np.array([products[p]["apr"] for p in product], dtype=float),
            "annual_fee": np.array([products[p]["annual_fee"] for p in product], dtype=float),
            "open_month": pd.to_datetime(open_month),
            "open_month_index": open_idx.astype(int),
            "initial_segment": cust["behaviour_segment"].to_numpy(),
        }
    )
    return accounts
