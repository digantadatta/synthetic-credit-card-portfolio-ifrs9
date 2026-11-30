"""Month-by-month statement simulation (vectorised across accounts).

Timing convention for a statement at month ``t``:

* ``opening_balance`` is the previous statement's ``closing_balance``.
* ``minimum_due_prev`` is the minimum due printed on the previous statement and
  payable during month ``t``.
* A payment below ``minimum_due_prev`` is a missed payment: the delinquency cycle
  counter increases by one, otherwise it resets to zero (paying the full minimum due,
  which includes any past-due amount, cures the account).
* ``dpd_days = 30 * cycles``. At ``chargeoff_cycles`` (180 DPD) the balance is written
  off and the account produces no further statements.
* ``closing_balance = opening_balance - payment + purchases + interest + late_fee
  + annual_fee + gst`` (every component rounded to paise, so it reconciles exactly).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ccportfolio.config import Config

logger = logging.getLogger(__name__)

PAYMENT_TYPES = np.array(["no_due", "full", "minimum", "partial", "missed"], dtype=object)
_NO_DUE, _FULL, _MIN, _PARTIAL, _MISSED = range(5)


@dataclass
class SimulationResult:
    """Outputs of the statement simulation."""

    statements: pd.DataFrame
    transactions: pd.DataFrame
    chargeoffs: pd.DataFrame


def dpd_bucket(dpd_days: np.ndarray | pd.Series) -> np.ndarray:
    """Map days past due to the standard reporting buckets."""
    d = np.asarray(dpd_days)
    labels = np.array(["current", "1-30", "31-60", "61-90", "91-120", "121-150", "151-180", "180+"], dtype=object)
    idx = np.select(
        [d <= 0, d <= 30, d <= 60, d <= 90, d <= 120, d <= 150, d <= 180],
        [0, 1, 2, 3, 4, 5, 6],
        default=7,
    )
    return labels[idx]


def _late_fee(balance: np.ndarray, tiers: list[list[float]]) -> np.ndarray:
    uppers = np.array([t[0] for t in tiers], dtype=float)
    fees = np.array([t[1] for t in tiers], dtype=float)
    idx = np.minimum(np.searchsorted(uppers, balance, side="left"), len(fees) - 1)
    return fees[idx]


def simulate_statements(
    accounts: pd.DataFrame,
    macro: pd.DataFrame,
    cfg: Config,
    rng: np.random.Generator,
) -> SimulationResult:
    """Simulate monthly statements, spend-category summaries and charge-offs.

    Args:
        accounts: Account table.
        macro: Macro path from :func:`generate_macro_path`.
        cfg: Validated configuration.
        rng: Random generator dedicated to the simulation.

    Returns:
        A :class:`SimulationResult` with statements, transactions and charge-offs.
    """
    gen = cfg["generator"]
    stm_cfg = gen["statement"]
    n_months = int(gen["n_months"])
    start = pd.Period(gen["start_month"], freq="M")
    n = len(accounts)

    seg_names = list(gen["segments"])
    seg_index = {s: i for i, s in enumerate(seg_names)}
    seg = accounts["initial_segment"].map(seg_index).to_numpy().astype(int)
    spend_ratio = np.array([gen["segments"][s]["spend_ratio"] for s in seg_names])
    init_util = np.array([gen["segments"][s]["initial_utilisation"] for s in seg_names])
    cure_prob = np.array([gen["segments"][s]["cure_prob"] for s in seg_names])
    pay_p = np.array(
        [[gen["segments"][s]["pay_probs"][k] for k in ("full", "minimum", "partial", "missed")] for s in seg_names]
    )
    mig = gen["segment_migration"]
    t_idx, r_idx, d_idx = (seg_index.get(k, -1) for k in ("transactor", "revolver", "distressed"))

    products = gen["products"]
    limit = accounts["credit_limit"].to_numpy(dtype=float)
    apr_m = accounts["apr"].to_numpy(dtype=float) / 12.0
    annual_fee = accounts["annual_fee"].to_numpy(dtype=float)
    waiver = np.array([products[p]["fee_waiver_spend"] for p in accounts["product_tier"]], dtype=float)
    rec_mean = np.array([gen["recovery_rate_mean"][p] for p in accounts["product_tier"]], dtype=float)
    open_idx = accounts["open_month_index"].to_numpy(dtype=int)

    cat_names = list(gen["spend_categories"])
    base_share = np.array([gen["spend_categories"][c]["share"] for c in cat_names])
    avg_ticket = np.array([gen["spend_categories"][c]["avg_ticket"] for c in cat_names])
    cat_share = rng.dirichlet(base_share * 12.0, size=n)
    total_index = np.array(gen["seasonality"]["total_index"], dtype=float)
    uplift = np.ones((12, len(cat_names)))
    for month_str, ups in gen["seasonality"]["category_uplift"].items():
        for cat, mult in ups.items():
            uplift[int(month_str) - 1, cat_names.index(cat)] = mult

    propensity = rng.lognormal(0.0, 0.40, size=n)
    z_path = macro["macro_factor"].to_numpy(dtype=float)
    sens = float(cfg["macro"]["miss_sensitivity"])
    min_pct, min_floor = float(stm_cfg["min_due_pct"]), float(stm_cfg["min_due_floor"])

    # ---- initial state -------------------------------------------------------------
    seasoned = open_idx < 0
    balance = np.zeros(n)
    noise = rng.lognormal(0.0, 0.30, size=n)
    balance[seasoned] = np.minimum(limit * init_util[seg] * noise, 0.97 * limit)[seasoned]
    balance = np.round(balance, 2)
    min_due_prev = np.where(balance > 0, np.minimum(balance, np.maximum(min_floor, min_pct * balance)), 0.0)
    min_due_prev = np.round(min_due_prev, 2)
    cycles = np.zeros(n, dtype=int)
    charged_off = np.zeros(n, dtype=bool)
    purch_hist = np.zeros((n, 12))
    purch_hist[seasoned] = (limit * spend_ratio[seg] * propensity)[seasoned, None]

    stm_frames: list[pd.DataFrame] = []
    txn_frames: list[pd.DataFrame] = []
    co_rows: dict[str, list] = {"acc": [], "month_index": [], "amount": [], "recovery": []}
    account_ids = accounts["account_id"].to_numpy()

    for t in range(n_months):
        period = start + t
        cal = period.month - 1
        z = z_path[t]
        active = (open_idx <= t) & ~charged_off
        ix = np.flatnonzero(active)
        if ix.size == 0:
            continue

        # ---- behaviour drift ------------------------------------------------------
        u = rng.random(n)
        if r_idx >= 0 and d_idx >= 0:
            to_d = active & (seg == r_idx) & (u < mig["revolver_to_distressed"] * np.exp(sens * z))
            to_r = active & (seg == d_idx) & (u < mig["distressed_to_revolver"])
            seg[to_d] = d_idx
            seg[to_r] = r_idx
        if t_idx >= 0 and r_idx >= 0:
            t_to_r = active & (seg == t_idx) & (u < mig["transactor_to_revolver"])
            seg[t_to_r] = r_idx

        # ---- payment decision -----------------------------------------------------
        opening = balance.copy()
        due = active & (min_due_prev > 0) & (opening > 0)
        ptype = np.full(n, _NO_DUE)
        probs = pay_p[seg].copy()
        p_miss = np.minimum(0.9, probs[:, 3] * np.exp(sens * z))
        probs[:, :3] *= ((1.0 - p_miss) / (1.0 - probs[:, 3]))[:, None]
        probs[:, 3] = p_miss
        draw = rng.random(n)
        choice = (draw[:, None] > np.cumsum(probs, axis=1)).sum(axis=1)  # 0..3
        choice = np.minimum(choice, 3)
        current_choice = np.array([_FULL, _MIN, _PARTIAL, _MISSED])[choice]

        p_cure = cure_prob[seg] * gen["cure_decay"] ** np.maximum(cycles - 1, 0) * np.exp(-0.5 * sens * z)
        cures = rng.random(n) < np.clip(p_cure, 0.0, 0.95)
        cure_full = rng.random(n) < 0.30
        delinquent_choice = np.where(cures, np.where(cure_full, _FULL, _MIN), _MISSED)

        ptype = np.where(due, np.where(cycles > 0, delinquent_choice, current_choice), _NO_DUE)

        frac = rng.uniform(0.1, 0.9, size=n)
        token = np.where(rng.random(n) < 0.35, rng.uniform(0.0, 0.8, size=n), 0.0)
        payment = np.select(
            [ptype == _FULL, ptype == _MIN, ptype == _PARTIAL, ptype == _MISSED],
            [opening, min_due_prev, min_due_prev + frac * (opening - min_due_prev), token * min_due_prev],
            default=0.0,
        )
        payment = np.round(np.minimum(payment, opening), 2)
        payment = np.where(due, payment, 0.0)
        # A "minimum" or "partial" payment that equals the balance is a full payment.
        ptype = np.where(due & (payment >= opening - 0.005) & (ptype != _MISSED), _FULL, ptype)

        missed = due & (payment < min_due_prev - 0.005)
        ptype = np.where(missed, _MISSED, ptype)
        cycles_new = np.where(missed, cycles + 1, 0)

        # ---- interest and fees ----------------------------------------------------
        revolving = np.maximum(opening - payment, 0.0)
        interest = np.where(due & (payment < opening - 0.005), np.round(revolving * apr_m, 2), 0.0)
        late_fee = np.where(missed, _late_fee(opening, stm_cfg["late_fee_tiers"]), 0.0)
        anniversary = active & (t > open_idx) & (((t - open_idx) % 12) == 0)
        trailing_spend = purch_hist.sum(axis=1)
        fee = np.where(anniversary & (trailing_spend < waiver), annual_fee, 0.0)
        gst = np.round(stm_cfg["gst_rate"] * (interest + late_fee + fee), 2)

        # ---- purchases -------------------------------------------------------------
        target = (
            limit * spend_ratio[seg] * propensity * total_index[cal] * rng.lognormal(0.0, 0.35, size=n)
        )
        inactive_month = rng.random(n) < 0.05
        blocked = cycles_new >= gen["block_spend_at_cycles"]
        available = np.maximum(limit - revolving - interest - late_fee - fee - gst, 0.0)
        purchases = np.where(active & ~blocked & ~inactive_month, np.minimum(target, available), 0.0)
        purchases = np.round(purchases, 2)

        closing = np.round(opening - payment + purchases + interest + late_fee + fee + gst, 2)
        past_due = np.where(missed, np.maximum(min_due_prev - payment, 0.0), 0.0)
        min_due = np.where(
            closing > 0, np.minimum(closing, np.maximum(min_floor, min_pct * closing) + past_due), 0.0
        )
        min_due = np.round(min_due, 2)

        # ---- charge-off ------------------------------------------------------------
        co = active & (cycles_new >= gen["chargeoff_cycles"])
        status = np.where(co, "charged_off", "active")
        if co.any():
            co_ix = np.flatnonzero(co)
            m = rec_mean[co_ix]
            rate = rng.beta(m * 8.0, (1.0 - m) * 8.0)
            co_rows["acc"].extend(co_ix.tolist())
            co_rows["month_index"].extend([t] * co_ix.size)
            co_rows["amount"].extend(closing[co_ix].tolist())
            co_rows["recovery"].extend(np.round(rate * closing[co_ix], 2).tolist())

        stm_frames.append(
            pd.DataFrame(
                {
                    "account_id": account_ids[ix],
                    "month_index": t,
                    "statement_month": period.to_timestamp(),
                    "credit_limit": limit[ix],
                    "opening_balance": opening[ix],
                    "minimum_due_prev": min_due_prev[ix],
                    "payment": payment[ix],
                    "payment_type": PAYMENT_TYPES[ptype[ix]],
                    "purchases": purchases[ix],
                    "interest": interest[ix],
                    "late_fee": late_fee[ix],
                    "annual_fee": fee[ix],
                    "gst": gst[ix],
                    "closing_balance": closing[ix],
                    "minimum_due": min_due[ix],
                    "utilisation": np.round(closing[ix] / limit[ix], 4),
                    "dpd_days": 30 * cycles_new[ix],
                    "account_status": status[ix],
                    "true_segment": np.array(seg_names, dtype=object)[seg[ix]],
                }
            )
        )

        # ---- spend category summary ----------------------------------------------
        spend_ix = ix[purchases[ix] > 0]
        if spend_ix.size:
            w = cat_share[spend_ix] * uplift[cal]
            w /= w.sum(axis=1, keepdims=True)
            amt = np.round(purchases[spend_ix, None] * w, 2)
            resid = np.round(purchases[spend_ix] - amt.sum(axis=1), 2)
            top = amt.argmax(axis=1)
            amt[np.arange(spend_ix.size), top] += resid
            amt = np.round(amt, 2)
            cnt = np.maximum(1, rng.poisson(amt / avg_ticket[None, :] + 0.3))
            r, c = np.nonzero(amt > 0)
            txn_frames.append(
                pd.DataFrame(
                    {
                        "account_id": account_ids[spend_ix[r]],
                        "month_index": t,
                        "statement_month": period.to_timestamp(),
                        "category": np.array(cat_names, dtype=object)[c],
                        "txn_count": cnt[r, c].astype(int),
                        "amount": amt[r, c],
                    }
                )
            )

        # ---- roll state forward -----------------------------------------------------
        purch_hist[:, t % 12] = np.where(active, purchases, purch_hist[:, t % 12])
        balance = np.where(active, closing, balance)
        min_due_prev = np.where(active, min_due, min_due_prev)
        cycles = np.where(active, cycles_new, cycles)
        charged_off |= co

    statements = pd.concat(stm_frames, ignore_index=True)
    transactions = pd.concat(txn_frames, ignore_index=True)
    chargeoffs = pd.DataFrame(
        {
            "account_id": account_ids[np.array(co_rows["acc"], dtype=int)],
            "chargeoff_month_index": np.array(co_rows["month_index"], dtype=int),
            "chargeoff_amount": np.array(co_rows["amount"], dtype=float),
            "recovery_amount": np.array(co_rows["recovery"], dtype=float),
        }
    )
    logger.info(
        "Simulated %d statements, %d category rows, %d charge-offs",
        len(statements),
        len(transactions),
        len(chargeoffs),
    )
    return SimulationResult(statements=statements, transactions=transactions, chargeoffs=chargeoffs)
