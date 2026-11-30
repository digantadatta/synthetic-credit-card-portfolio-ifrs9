"""Monthly macro-economic stress factor.

The factor is a zero-centred AR(1) process plus an optional, deterministic stress
episode (a half-sine bump). Positive values mean a weaker economy: more missed
payments and lower cure rates in the statement simulation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ccportfolio.config import Config


def generate_macro_path(cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate the macro stress factor for every month of the observation window.

    Args:
        cfg: Validated configuration.
        rng: Random generator dedicated to the macro path.

    Returns:
        DataFrame with ``month_index``, ``statement_month``, ``macro_factor`` and
        ``festival_season`` (October/November flag).
    """
    gen, mac = cfg["generator"], cfg["macro"]
    n = int(gen["n_months"])
    start = pd.Period(gen["start_month"], freq="M")

    ar = np.zeros(n)
    eps = rng.standard_normal(n)
    for t in range(n):
        prev = ar[t - 1] if t > 0 else 0.0
        ar[t] = mac["ar_coefficient"] * prev + mac["noise_sd"] * eps[t]

    stress = np.zeros(n)
    s0, length = int(mac["stress_start"]), int(mac["stress_length"])
    for t in range(max(0, s0), min(n, s0 + length)):
        stress[t] = mac["stress_peak"] * np.sin(np.pi * (t - s0 + 0.5) / length)

    months = [start + t for t in range(n)]
    return pd.DataFrame(
        {
            "month_index": np.arange(n),
            "statement_month": pd.to_datetime([m.to_timestamp() for m in months]),
            "macro_factor": np.round(ar + stress, 4),
            "festival_season": [m.month in (10, 11) for m in months],
        }
    )
