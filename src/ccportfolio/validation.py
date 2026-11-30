"""Data-quality checks: keys, referential integrity, reconciliation and DPD logic."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ccportfolio.generator import Portfolio

logger = logging.getLogger(__name__)

TOL = 0.011  # one paisa of rounding tolerance plus float noise


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one validation check."""

    name: str
    passed: bool
    failures: int
    detail: str


def _result(name: str, bad: int, detail: str) -> CheckResult:
    return CheckResult(name=name, passed=bad == 0, failures=int(bad), detail=detail)


def check_primary_keys(p: Portfolio) -> list[CheckResult]:
    """Primary keys are unique and non-null."""
    specs = {
        "customers": ["customer_id"],
        "accounts": ["account_id"],
        "monthly_statements": ["account_id", "month_index"],
        "transactions_summary": ["account_id", "month_index", "category"],
        "macro": ["month_index"],
    }
    out = []
    for table, keys in specs.items():
        df = getattr(p, table)
        bad = int(df.duplicated(keys).sum() + df[keys].isna().any(axis=1).sum())
        out.append(_result(f"pk_unique:{table}", bad, f"key={keys}"))
    return out


def check_referential_integrity(p: Portfolio) -> list[CheckResult]:
    """Every child row points to an existing parent row."""
    acc_cust = ~p.accounts["customer_id"].isin(p.customers["customer_id"])
    stm_acc = ~p.monthly_statements["account_id"].isin(p.accounts["account_id"])
    stm_keys = pd.MultiIndex.from_frame(p.monthly_statements[["account_id", "month_index"]])
    txn_keys = pd.MultiIndex.from_frame(p.transactions_summary[["account_id", "month_index"]])
    txn_stm = ~txn_keys.isin(stm_keys)
    stm_macro = ~p.monthly_statements["month_index"].isin(p.macro["month_index"])
    cust_no_acc = ~p.customers["customer_id"].isin(p.accounts["customer_id"])
    return [
        _result("fk:accounts.customer_id->customers", int(acc_cust.sum()), "orphan accounts"),
        _result("fk:statements.account_id->accounts", int(stm_acc.sum()), "orphan statements"),
        _result("fk:transactions->statements", int(txn_stm.sum()), "orphan category rows"),
        _result("fk:statements.month_index->macro", int(stm_macro.sum()), "months without macro factor"),
        _result("customers_have_accounts", int(cust_no_acc.sum()), "customers without any card"),
    ]


def check_balances(p: Portfolio) -> list[CheckResult]:
    """Statement arithmetic reconciles and balances carry forward month to month."""
    s = p.monthly_statements.sort_values(["account_id", "month_index"])
    expected = (
        s["opening_balance"] - s["payment"] + s["purchases"] + s["interest"]
        + s["late_fee"] + s["annual_fee"] + s["gst"]
    )
    recon = (expected - s["closing_balance"]).abs() > TOL

    prev_close = s.groupby("account_id")["closing_balance"].shift(1)
    carry = prev_close.notna() & ((prev_close - s["opening_balance"]).abs() > TOL)
    prev_min = s.groupby("account_id")["minimum_due"].shift(1)
    min_carry = prev_min.notna() & ((prev_min - s["minimum_due_prev"]).abs() > TOL)

    gaps = s.groupby("account_id")["month_index"].diff().fillna(1) != 1

    txn_sum = p.transactions_summary.groupby(["account_id", "month_index"])["amount"].sum()
    purch = s.set_index(["account_id", "month_index"])["purchases"]
    txn_sum = txn_sum.reindex(purch.index, fill_value=0.0)
    txn_recon = (txn_sum - purch).abs() > 0.05

    util = (s["closing_balance"] / s["credit_limit"] - s["utilisation"]).abs() > 1e-3
    return [
        _result("balance_reconciles", int(recon.sum()), "opening - payment + charges = closing"),
        _result("opening_equals_prior_closing", int(carry.sum()), "balance carry-forward"),
        _result("minimum_due_carries_forward", int(min_carry.sum()), "min due carry-forward"),
        _result("contiguous_months", int(gaps.sum()), "no missing statement months"),
        _result("category_spend_equals_purchases", int(txn_recon.sum()), "transactions summary vs purchases"),
        _result("utilisation_consistent", int(util.sum()), "utilisation = closing / limit"),
    ]


def check_value_ranges(p: Portfolio) -> list[CheckResult]:
    """No negative limits, amounts or balances; sensible categorical domains."""
    s = p.monthly_statements
    money = ["payment", "purchases", "interest", "late_fee", "annual_fee", "gst", "minimum_due"]
    neg_money = (s[money] < -TOL).any(axis=1)
    neg_bal = (s["closing_balance"] < -TOL) | (s["opening_balance"] < -TOL)
    overpay = s["payment"] > s["opening_balance"] + TOL
    bad_limit = int((p.accounts["credit_limit"] <= 0).sum() + (s["credit_limit"] <= 0).sum())
    min_gt_bal = s["minimum_due"] > s["closing_balance"] + TOL
    bad_age = ~p.customers["age"].between(18, 100)
    bad_score = ~p.customers["bureau_score_at_onboarding"].between(300, 900)
    bad_income = p.customers["annual_income_inr"] <= 0
    bad_txn = (p.transactions_summary["amount"] <= 0) | (p.transactions_summary["txn_count"] <= 0)
    return [
        _result("no_negative_amounts", int(neg_money.sum()), str(money)),
        _result("no_negative_balances", int(neg_bal.sum()), "opening/closing >= 0"),
        _result("payment_not_above_balance", int(overpay.sum()), "no overpayment"),
        _result("credit_limit_positive", bad_limit, "limit > 0"),
        _result("minimum_due_not_above_balance", int(min_gt_bal.sum()), "min due <= closing"),
        _result("customer_age_in_range", int(bad_age.sum()), "18 <= age <= 100"),
        _result("bureau_score_in_range", int(bad_score.sum()), "300..900"),
        _result("income_positive", int(bad_income.sum()), "annual income > 0"),
        _result("transaction_rows_positive", int(bad_txn.sum()), "amount and count > 0"),
    ]


def check_dpd_consistency(p: Portfolio) -> list[CheckResult]:
    """DPD evolves exactly as implied by payments versus the minimum due."""
    s = p.monthly_statements.sort_values(["account_id", "month_index"])
    missed = (s["minimum_due_prev"] > 0) & (s["payment"] < s["minimum_due_prev"] - 0.005)
    prev_dpd = s.groupby("account_id")["dpd_days"].shift(1).fillna(0)
    expected = np.where(missed, prev_dpd + 30, 0)
    dpd_bad = s["dpd_days"].to_numpy() != expected
    type_bad = missed != (s["payment_type"] == "missed")
    late_fee_bad = (s["late_fee"] > 0) & ~missed

    acc = p.accounts.set_index("account_id")
    last = s.groupby("account_id").tail(1).set_index("account_id")
    co_ids = acc.index[acc["account_status"] == "charged_off"]
    co_not_last = (last.loc[co_ids, "account_status"] != "charged_off").sum() if len(co_ids) else 0
    co_dpd = (last.loc[co_ids, "dpd_days"] < 180).sum() if len(co_ids) else 0
    co_amount = (
        (last.loc[co_ids, "closing_balance"] - acc.loc[co_ids, "chargeoff_amount"]).abs() > TOL
    ).sum() if len(co_ids) else 0
    rec_bad = ((acc["recovery_amount"] < 0) | (acc["recovery_amount"] > acc["chargeoff_amount"] + TOL)).sum()
    pre_open = (
        s.merge(p.accounts[["account_id", "open_month_index"]], on="account_id")
        .eval("month_index < open_month_index")
        .sum()
    )
    return [
        _result("dpd_follows_payments", int(dpd_bad.sum()), "dpd = prev + 30 if missed else 0"),
        _result("payment_type_matches_dpd", int(type_bad.sum()), "missed flag vs payment_type"),
        _result("late_fee_only_when_missed", int(late_fee_bad.sum()), "late fee implies missed payment"),
        _result("chargeoff_is_last_statement", int(co_not_last), "no statements after write-off"),
        _result("chargeoff_at_180_dpd", int(co_dpd), "write-off at 180+ DPD"),
        _result("chargeoff_amount_matches_balance", int(co_amount), "write-off = last closing balance"),
        _result("recovery_within_chargeoff", int(rec_bad), "0 <= recovery <= charge-off"),
        _result("no_statements_before_open", int(pre_open), "statement month >= open month"),
    ]


ALL_CHECKS: tuple[Callable[[Portfolio], list[CheckResult]], ...] = (
    check_primary_keys,
    check_referential_integrity,
    check_balances,
    check_value_ranges,
    check_dpd_consistency,
)


def run_all_checks(p: Portfolio) -> pd.DataFrame:
    """Run every validation check and return a tidy results table."""
    results: list[CheckResult] = []
    for check in ALL_CHECKS:
        results.extend(check(p))
    df = pd.DataFrame([r.__dict__ for r in results])
    n_fail = int((~df["passed"]).sum())
    if n_fail:
        logger.error("%d of %d validation checks failed", n_fail, len(df))
    else:
        logger.info("All %d validation checks passed", len(df))
    return df
