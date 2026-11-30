"""Data dictionary for every generated table, rendered to Markdown."""

from __future__ import annotations

from pathlib import Path

DATA_DICTIONARY: dict[str, dict[str, tuple[str, str]]] = {
    "customers": {
        "customer_id": ("string", "Primary key, synthetic identifier `C0000001`."),
        "synthetic_name": ("string", "Optional Faker en_IN name (only when `synthetic_names: true`)."),
        "age": ("int", "Age in years at the start of the observation window."),
        "city": ("string", "City of residence (public city names; no addresses)."),
        "city_tier": ("string", "`tier_1`, `tier_2` or `tier_3`."),
        "occupation": ("string", "Occupation group (salaried, self_employed, business_owner, professional, gig_contract, retired)."),
        "annual_income_inr": ("float", "Annual income in INR, rounded to the nearest 1,000."),
        "income_band": ("string", "Income band label (`<5L`, `5-10L`, `10-25L`, `25-50L`, `50L+`)."),
        "bureau_score_at_onboarding": ("int", "Synthetic bureau-style score at onboarding, 300-900."),
        "behaviour_segment": ("string", "Latent behaviour segment at onboarding (transactor / revolver / distressed). Ground truth; not a model input."),
        "onboarding_month": ("date", "Open month of the customer's first card."),
    },
    "accounts": {
        "account_id": ("string", "Primary key, synthetic identifier `A00000001`."),
        "customer_id": ("string", "Foreign key to `customers`."),
        "product_tier": ("string", "Card product: classic, gold, platinum, signature."),
        "credit_limit": ("float", "Credit limit in INR (> 0)."),
        "apr": ("float", "Annual percentage rate on revolving balances (decimal)."),
        "annual_fee": ("float", "Annual fee in INR (waived above the product spend threshold)."),
        "open_month": ("date", "Month the account was opened (may precede the window)."),
        "open_month_index": ("int", "Open month relative to the first statement month (negative = seasoned)."),
        "initial_segment": ("string", "Behaviour segment at the start of the simulation (ground truth)."),
        "chargeoff_month": ("date", "Month of write-off at 180 DPD; null if not written off."),
        "chargeoff_amount": ("float", "Balance written off in INR (0 if not written off)."),
        "recovery_amount": ("float", "Post write-off recoveries in INR."),
        "account_status": ("string", "`active` or `charged_off` at the end of the window."),
    },
    "monthly_statements": {
        "account_id": ("string", "Foreign key to `accounts`; with `month_index` forms the primary key."),
        "month_index": ("int", "0-based month within the observation window; foreign key to `macro`."),
        "statement_month": ("date", "Statement month (first day of month)."),
        "credit_limit": ("float", "Credit limit in force for the statement."),
        "opening_balance": ("float", "Previous statement's closing balance."),
        "minimum_due_prev": ("float", "Minimum due printed on the previous statement, payable this month."),
        "payment": ("float", "Payment received this month (never above the opening balance)."),
        "payment_type": ("string", "`full`, `minimum`, `partial`, `missed` (below minimum due) or `no_due`."),
        "purchases": ("float", "Retail spend posted this month; equals the sum of `transactions_summary.amount`."),
        "interest": ("float", "Finance charge on the revolving balance (APR / 12)."),
        "late_fee": ("float", "Tiered late-payment fee, charged only when the payment is missed."),
        "annual_fee": ("float", "Annual fee on the account anniversary unless waived."),
        "gst": ("float", "18% GST on interest and fees."),
        "closing_balance": ("float", "opening - payment + purchases + interest + late_fee + annual_fee + gst."),
        "minimum_due": ("float", "max(5% of closing, INR 200) plus any past-due amount, capped at closing."),
        "utilisation": ("float", "closing_balance / credit_limit."),
        "dpd_days": ("int", "Days past due: 30 x consecutive missed minimum payments."),
        "account_status": ("string", "`active`, or `charged_off` in the write-off month."),
        "true_segment": ("string", "Latent behaviour segment in this month (ground truth, drifts over time)."),
    },
    "transactions_summary": {
        "account_id": ("string", "Foreign key to `monthly_statements` (with `month_index`)."),
        "month_index": ("int", "Statement month index."),
        "statement_month": ("date", "Statement month."),
        "category": ("string", "Merchant category (groceries, dining, fuel, utilities_bills, online_shopping, apparel, electronics, travel, entertainment, jewellery)."),
        "txn_count": ("int", "Number of card transactions in the category (> 0)."),
        "amount": ("float", "Spend in INR in the category (> 0)."),
    },
    "macro": {
        "month_index": ("int", "Primary key, 0-based month."),
        "statement_month": ("date", "Calendar month."),
        "macro_factor": ("float", "Macro stress factor (0 = neutral, positive = weaker economy)."),
        "festival_season": ("bool", "True in October and November (festival-season spend peak)."),
    },
}


def render_markdown() -> str:
    """Render the data dictionary as Markdown."""
    lines = [
        "# Data dictionary",
        "",
        "All tables are synthetic and generated by `python -m ccportfolio generate`.",
        "Monetary values are in INR. Relationships: `customers 1-* accounts 1-* monthly_statements 1-* transactions_summary`,",
        "and `monthly_statements *-1 macro` on `month_index`.",
        "",
    ]
    for table, cols in DATA_DICTIONARY.items():
        lines += [f"## `{table}`", "", "| Column | Type | Description |", "|---|---|---|"]
        lines += [f"| `{c}` | {t} | {d} |" for c, (t, d) in cols.items()]
        lines.append("")
    return "\n".join(lines)


def write_markdown(path: str | Path) -> Path:
    """Write the data dictionary to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(), encoding="utf-8")
    return out
