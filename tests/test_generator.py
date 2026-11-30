import pandas as pd
from pandas.testing import assert_frame_equal

from ccportfolio.config import load_config
from ccportfolio.dictionary import DATA_DICTIONARY
from ccportfolio.generator import generate_portfolio

TINY = {"seed": 11, "generator": {"n_customers": 150, "n_months": 6}}


def test_same_seed_is_deterministic():
    a = generate_portfolio(load_config(overrides=TINY))
    b = generate_portfolio(load_config(overrides=TINY))
    for name, df in a.tables().items():
        assert_frame_equal(df, b.tables()[name], check_exact=True)


def test_different_seed_changes_data():
    a = generate_portfolio(load_config(overrides=TINY))
    b = generate_portfolio(load_config(overrides={**TINY, "seed": 12}))
    assert not a.monthly_statements["closing_balance"].equals(b.monthly_statements["closing_balance"])


def test_table_shapes(small_portfolio, small_cfg):
    p = small_portfolio
    assert len(p.customers) == small_cfg["generator"]["n_customers"]
    assert len(p.accounts) >= len(p.customers)
    assert p.monthly_statements["month_index"].max() == small_cfg["generator"]["n_months"] - 1
    assert len(p.macro) == small_cfg["generator"]["n_months"]


def test_every_column_is_documented(small_portfolio):
    for name, df in small_portfolio.tables().items():
        undocumented = set(df.columns) - set(DATA_DICTIONARY[name])
        assert not undocumented, f"{name}: {undocumented}"


def test_behaviour_segments_differ(small_portfolio):
    s = small_portfolio.monthly_statements
    full_share = s[s["payment_type"] != "no_due"].groupby("true_segment")["payment_type"].apply(
        lambda x: (x == "full").mean()
    )
    assert full_share["transactor"] > full_share["revolver"] > full_share["distressed"]
    max_dpd = s.groupby("true_segment")["dpd_days"].apply(lambda x: (x >= 30).mean())
    assert max_dpd["distressed"] > max_dpd["transactor"]


def test_festival_season_lifts_spend():
    p = generate_portfolio(load_config(overrides={"seed": 5, "generator": {"n_customers": 300, "n_months": 12}}))
    s = p.monthly_statements.copy()
    s["festival"] = pd.to_datetime(s["statement_month"]).dt.month.isin([10, 11])
    per_acc = s.groupby("festival")["purchases"].mean()
    assert per_acc[True] > 1.1 * per_acc[False]
    t = p.transactions_summary.copy()
    t["festival"] = pd.to_datetime(t["statement_month"]).dt.month.isin([10, 11])
    share = t.groupby(["festival", "category"])["amount"].sum()
    jewel_share = share.xs("jewellery", level="category") / share.groupby(level="festival").sum()
    assert jewel_share[True] > jewel_share[False]


def test_no_real_pii_columns(small_portfolio):
    forbidden = {"name", "phone", "email", "address", "pan", "aadhaar", "card_number"}
    cols = {c.lower() for df in small_portfolio.tables().values() for c in df.columns}
    assert not cols & forbidden
