"""IFRS 9 staging with significant-increase-in-credit-risk (SICR) rules.

* Stage 3 (credit-impaired): DPD >= ``default_dpd`` (90).
* Stage 2 (SICR): DPD >= ``dpd_backstop`` (30, rebuttable presumption), or the
  12-month PD has deteriorated relative to initial recognition by at least
  ``pd_ratio_threshold`` times *and* by at least ``pd_abs_threshold`` in absolute terms.
* Stage 1: everything else.
"""

from __future__ import annotations

import numpy as np

STAGE_REASONS = ("performing", "pd_deterioration", "30dpd_backstop", "90dpd_default")


def assign_stage(
    dpd_days: np.ndarray,
    pd_now: np.ndarray,
    pd_origination: np.ndarray,
    dpd_backstop: int = 30,
    default_dpd: int = 90,
    pd_ratio_threshold: float = 2.5,
    pd_abs_threshold: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign IFRS 9 stages.

    Args:
        dpd_days: Days past due at the reporting date.
        pd_now: 12-month PD at the reporting date.
        pd_origination: 12-month PD at initial recognition.
        dpd_backstop: DPD at or above which an exposure is Stage 2.
        default_dpd: DPD at or above which an exposure is Stage 3.
        pd_ratio_threshold: Relative PD increase that signals SICR.
        pd_abs_threshold: Minimum absolute PD increase for the relative test.

    Returns:
        Tuple ``(stage, reason)`` of integer stages (1/2/3) and reason labels.
    """
    dpd = np.asarray(dpd_days, dtype=float)
    now = np.asarray(pd_now, dtype=float)
    orig = np.maximum(np.asarray(pd_origination, dtype=float), 1e-9)

    default = dpd >= default_dpd
    backstop = dpd >= dpd_backstop
    deteriorated = (now / orig >= pd_ratio_threshold) & (now - orig >= pd_abs_threshold)

    stage = np.select([default, backstop | deteriorated], [3, 2], default=1).astype(int)
    reason = np.select(
        [default, backstop, deteriorated],
        ["90dpd_default", "30dpd_backstop", "pd_deterioration"],
        default="performing",
    ).astype(object)
    return stage, reason
