"""Probability of default: a logistic behavioural scorecard (12-month PD) and a
roll-rate (Markov) term structure used to extend it to lifetime PD.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ccportfolio.ifrs9.features import FEATURES

logger = logging.getLogger(__name__)

PD_FLOOR = 0.0003  # 3 bps regulatory-style floor
PD_CAP = 0.9999


@dataclass
class PDModel:
    """Fitted 12-month PD scorecard with hold-out diagnostics."""

    pipeline: Pipeline
    features: tuple[str, ...]
    metrics: dict[str, float]
    coefficients: pd.DataFrame

    def predict(self, panel: pd.DataFrame) -> np.ndarray:
        """Return floored and capped 12-month PDs for the rows of ``panel``."""
        pd12 = self.pipeline.predict_proba(panel[list(self.features)].to_numpy())[:, 1]
        return np.clip(pd12, PD_FLOOR, PD_CAP)


def fit_pd_model(
    panel: pd.DataFrame,
    seed: int,
    test_size: float = 0.3,
    c: float = 1.0,
    default_cycles: int = 3,
) -> PDModel:
    """Fit a logistic regression on performing, fully observed account-months.

    The train/test split is done by account so the same account never appears in both.
    """
    dev = panel[panel["outcome_observable"] & (panel["cycles"] < default_cycles)]
    if dev["default_next_12m"].nunique() < 2:
        raise ValueError("PD development sample needs both defaults and non-defaults; generate more data")

    accounts = dev["account_id"].unique()
    rng = np.random.default_rng(seed)
    test_ids = set(rng.choice(accounts, size=int(len(accounts) * test_size), replace=False))
    is_test = dev["account_id"].isin(test_ids).to_numpy()
    x = dev[list(FEATURES)].to_numpy()
    y = dev["default_next_12m"].to_numpy()

    pipe = Pipeline(
        [("scale", StandardScaler()), ("logit", LogisticRegression(C=c, max_iter=2000))]
    )
    pipe.fit(x[~is_test], y[~is_test])
    p_train = pipe.predict_proba(x[~is_test])[:, 1]
    p_test = pipe.predict_proba(x[is_test])[:, 1] if is_test.any() else p_train

    def _auc(yy: np.ndarray, pp: np.ndarray) -> float:
        return float(roc_auc_score(yy, pp)) if len(np.unique(yy)) > 1 else float("nan")

    auc_train, auc_test = _auc(y[~is_test], p_train), _auc(y[is_test] if is_test.any() else y[~is_test], p_test)
    metrics = {
        "dev_rows": float(len(dev)),
        "dev_accounts": float(len(accounts)),
        "default_rate": float(y.mean()),
        "auc_train": auc_train,
        "auc_test": auc_test,
        "gini_test": 2 * auc_test - 1,
        "mean_pd_test": float(p_test.mean()),
        "observed_dr_test": float(y[is_test].mean()) if is_test.any() else float(y.mean()),
    }
    coefs = pd.DataFrame(
        {"feature": list(FEATURES), "coefficient": pipe.named_steps["logit"].coef_[0]}
    ).sort_values("coefficient", key=np.abs, ascending=False)
    logger.info("PD model: AUC train %.3f, test %.3f", auc_train, auc_test)
    return PDModel(pipeline=pipe, features=FEATURES, metrics=metrics, coefficients=coefs)


# ---------------------------------------------------------------------------------
# Roll-rate term structure
# ---------------------------------------------------------------------------------

ROLL_STATES = ("current", "30dpd", "60dpd", "default")


def roll_rate_matrix(panel: pd.DataFrame, default_cycles: int = 3) -> pd.DataFrame:
    """Estimate the monthly transition matrix between delinquency states.

    States are 0, 1, 2 missed cycles and an absorbing default state (``default_cycles``+).
    """
    k = default_cycles
    cur = panel["cycles"].clip(upper=k)
    nxt = panel.groupby("account_id", sort=False)["cycles"].shift(-1).clip(upper=k)
    mask = nxt.notna() & (cur < k)
    counts = pd.crosstab(cur[mask].astype(int), nxt[mask].astype(int)).reindex(
        index=range(k + 1), columns=range(k + 1), fill_value=0
    )
    mat = np.array(counts.to_numpy(), dtype=float, copy=True)
    mat[k, :] = 0.0
    mat[k, k] = 1.0
    row_sums = mat.sum(axis=1, keepdims=True)
    empty = row_sums[:, 0] == 0
    mat[empty] = np.eye(k + 1)[empty]
    mat = mat / mat.sum(axis=1, keepdims=True)
    labels = list(ROLL_STATES) if k == 3 else [f"c{i}" for i in range(k)] + ["default"]
    return pd.DataFrame(mat, index=labels, columns=labels)


def cumulative_default_curve(matrix: pd.DataFrame, horizon: int) -> np.ndarray:
    """Cumulative default probability by starting state and month ``1..horizon``.

    Returns:
        Array of shape ``(n_states - 1, horizon)``.
    """
    p = matrix.to_numpy()
    k = p.shape[0] - 1
    out = np.zeros((k, horizon))
    power = np.eye(k + 1)
    for h in range(horizon):
        power = power @ p
        out[:, h] = power[:k, k]
    return out


def account_pd_curves(
    pd12: np.ndarray, start_state: np.ndarray, base_curve: np.ndarray
) -> np.ndarray:
    """Scale the state-level curve to each account's 12-month PD (proportional hazards).

    For account ``i`` in state ``b``: ``H_i(h) = H_b(h) * H_i(12) / H_b(12)`` with
    ``H = -ln(1 - C)``, so the account curve passes exactly through its scorecard PD at
    month 12 while keeping the roll-rate shape at other horizons.

    Returns:
        Cumulative PD array of shape ``(n_accounts, horizon)``.
    """
    eps = 1e-12
    h_base = -np.log(np.clip(1.0 - base_curve, eps, 1.0))
    h_b12 = np.maximum(h_base[:, 11], eps)
    h_i12 = -np.log(np.clip(1.0 - pd12, eps, 1.0))
    scale = h_i12 / h_b12[start_state]
    h_i = h_base[start_state] * scale[:, None]
    return 1.0 - np.exp(-h_i)
