"""Shared fixtures: a small, fast portfolio generated once per test session."""

from __future__ import annotations

import pytest

from ccportfolio.config import load_config
from ccportfolio.generator import Portfolio, generate_portfolio

SMALL = {"seed": 7, "generator": {"n_customers": 600, "n_months": 18}}


@pytest.fixture(scope="session")
def small_cfg() -> dict:
    return load_config(overrides=SMALL)


@pytest.fixture(scope="session")
def small_portfolio(small_cfg: dict) -> Portfolio:
    return generate_portfolio(small_cfg)


@pytest.fixture(scope="session")
def ecl_result(small_portfolio: Portfolio, small_cfg: dict):
    from ccportfolio.ifrs9 import run_ecl

    return run_ecl(small_portfolio, small_cfg)
