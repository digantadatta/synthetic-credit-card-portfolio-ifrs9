import copy

from ccportfolio.generator import Portfolio
from ccportfolio.validation import run_all_checks


def _clone(p: Portfolio) -> Portfolio:
    return Portfolio(**{k: v.copy() for k, v in p.tables().items()}, metadata=copy.deepcopy(p.metadata))


def _failed(p: Portfolio) -> set[str]:
    res = run_all_checks(p)
    return set(res.loc[~res["passed"], "name"])


def test_generated_data_passes_all_checks(small_portfolio):
    res = run_all_checks(small_portfolio)
    assert res["passed"].all(), res[~res["passed"]]
    assert len(res) >= 30


def test_balance_tamper_detected(small_portfolio):
    p = _clone(small_portfolio)
    p.monthly_statements.loc[10, "closing_balance"] += 100.0
    assert "balance_reconciles" in _failed(p)


def test_orphan_account_detected(small_portfolio):
    p = _clone(small_portfolio)
    p.accounts.loc[0, "customer_id"] = "C9999999"
    assert "fk:accounts.customer_id->customers" in _failed(p)


def test_negative_limit_detected(small_portfolio):
    p = _clone(small_portfolio)
    p.accounts.loc[0, "credit_limit"] = -5000.0
    assert "credit_limit_positive" in _failed(p)


def test_dpd_inconsistency_detected(small_portfolio):
    p = _clone(small_portfolio)
    s = p.monthly_statements
    idx = s.index[(s["dpd_days"] == 0) & (s["payment_type"] == "full")][0]
    s.loc[idx, "dpd_days"] = 60
    assert "dpd_follows_payments" in _failed(p)


def test_category_spend_mismatch_detected(small_portfolio):
    p = _clone(small_portfolio)
    p.transactions_summary.loc[0, "amount"] += 500.0
    assert "category_spend_equals_purchases" in _failed(p)
