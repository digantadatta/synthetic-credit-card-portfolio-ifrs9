"""Forward-looking macro scenarios and their effect on PD and LGD."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ccportfolio.config import Config, ConfigError


@dataclass(frozen=True)
class Scenario:
    """One forward-looking macro scenario."""

    name: str
    weight: float
    macro_z: float
    lgd_multiplier: float


def load_scenarios(cfg: Config) -> list[Scenario]:
    """Read scenarios from the configuration and check the weights sum to one."""
    scen = [
        Scenario(name, float(s["weight"]), float(s["macro_z"]), float(s["lgd_multiplier"]))
        for name, s in cfg["ifrs9"]["scenarios"].items()
    ]
    total = sum(s.weight for s in scen)
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(f"scenario weights must sum to 1 (got {total})")
    return scen


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def shift_pd(cum_pd: np.ndarray, macro_z: float, sensitivity: float) -> np.ndarray:
    """Shift a cumulative PD curve in logit space by ``sensitivity * macro_z``.

    The transform is monotone, so a non-decreasing cumulative curve stays
    non-decreasing. ``macro_z = 0`` returns the input (up to clipping).
    """
    if macro_z == 0:
        return np.asarray(cum_pd, dtype=float)
    return 1.0 / (1.0 + np.exp(-(_logit(np.asarray(cum_pd)) + sensitivity * macro_z)))


def probability_weighted(values: dict[str, np.ndarray | float], scenarios: list[Scenario]) -> np.ndarray:
    """Probability-weight scenario results: ``sum_s w_s * value_s``."""
    return sum(s.weight * np.asarray(values[s.name], dtype=float) for s in scenarios)
