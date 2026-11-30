"""Configuration loading, deep-merging and validation.

The packaged ``default_config.yaml`` holds every parameter. A user YAML file only
needs the keys it wants to override; it is deep-merged on top of the defaults.
"""

from __future__ import annotations

import copy
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

Config = dict[str, Any]

_TOL = 1e-6


class ConfigError(ValueError):
    """Raised when a configuration is internally inconsistent."""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` recursively merged into ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_default_config() -> Config:
    """Load the configuration shipped with the package."""
    text = resources.files("ccportfolio").joinpath("default_config.yaml").read_text("utf-8")
    return yaml.safe_load(text)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load defaults, merge an optional YAML file and optional overrides, then validate.

    Args:
        path: Optional path to a YAML file with overrides.
        overrides: Optional in-memory overrides applied last (e.g. from CLI flags).

    Returns:
        The validated configuration dictionary.
    """
    cfg = load_default_config()
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        cfg = deep_merge(cfg, user)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate_config(cfg)
    return cfg


def _check_sum(values: list[float], name: str) -> None:
    total = float(sum(values))
    if abs(total - 1.0) > _TOL:
        raise ConfigError(f"{name} must sum to 1.0 (got {total:.6f})")


def validate_config(cfg: Config) -> None:
    """Validate structural and numerical consistency of a configuration.

    Raises:
        ConfigError: if any rule is violated.
    """
    gen = cfg["generator"]
    if int(gen["n_customers"]) <= 0:
        raise ConfigError("generator.n_customers must be positive")
    if int(gen["n_months"]) < 2:
        raise ConfigError("generator.n_months must be at least 2")

    _check_sum([t["share"] for t in gen["city_tiers"].values()], "city tier shares")
    _check_sum([o["share"] for o in gen["occupations"].values()], "occupation shares")
    _check_sum([s["share"] for s in gen["segments"].values()], "segment shares")
    _check_sum([c["share"] for c in gen["spend_categories"].values()], "spend category shares")
    for seg, spec in gen["segments"].items():
        _check_sum(list(spec["pay_probs"].values()), f"pay_probs for segment '{seg}'")
    for band, mix in gen["product_mix_by_income_band"].items():
        _check_sum(list(mix.values()), f"product mix for income band '{band}'")
        unknown = set(mix) - set(gen["products"])
        if unknown:
            raise ConfigError(f"unknown products {unknown} in mix for band '{band}'")
    for name, prod in gen["products"].items():
        if prod["limit_min"] <= 0 or prod["limit_max"] < prod["limit_min"]:
            raise ConfigError(f"invalid credit limit range for product '{name}'")
    if len(gen["seasonality"]["total_index"]) != 12:
        raise ConfigError("seasonality.total_index must have 12 values")

    ifrs = cfg["ifrs9"]
    weights = [s["weight"] for s in ifrs["scenarios"].values()]
    if any(w < 0 for w in weights):
        raise ConfigError("scenario weights must be non-negative")
    _check_sum(weights, "IFRS 9 scenario weights")
    if ifrs["sicr"]["dpd_backstop"] >= ifrs["default_dpd"]:
        raise ConfigError("SICR DPD backstop must be below the default DPD threshold")
    if ifrs["lifetime_months"] < 12:
        raise ConfigError("ifrs9.lifetime_months must be at least 12")
    for prod in gen["products"]:
        if prod not in ifrs["ccf"] or prod not in ifrs["lgd"]["assumed_recovery_rate"]:
            raise ConfigError(f"product '{prod}' is missing a CCF or LGD assumption")
        if not 0.0 <= ifrs["ccf"][prod] <= 1.0:
            raise ConfigError(f"CCF for '{prod}' must be within [0, 1]")
