"""ECL maths checked against hand-computed values."""

import numpy as np
import pandas as pd
import pytest

from ccportfolio.ifrs9.ecl import discounted_ecl, marginal_pd, stage_ecl
from ccportfolio.ifrs9.pd_model import account_pd_curves, cumulative_default_curve
from ccportfolio.ifrs9.risk_parameters import credibility_blend, exposure_at_default
from ccportfolio.ifrs9.scenarios import Scenario, probability_weighted, shift_pd


def test_marginal_pd_from_cumulative():
    assert marginal_pd(np.array([0.01, 0.03, 0.06])) == pytest.approx([0.01, 0.02, 0.03])


def test_discounted_ecl_hand_example():
    # mPD = [1%, 2%], LGD 50%, EAD 1,000, r = 1% per month
    # ECL = 0.01*0.5*1000/1.01 + 0.02*0.5*1000/1.01**2 = 4.950495 + 9.802960 = 14.753455
    ecl = discounted_ecl(np.array([0.01, 0.02]), 0.5, 1000.0, 0.01)
    assert ecl == pytest.approx(14.753455, abs=1e-6)
    assert discounted_ecl(np.array([0.01, 0.02]), 0.5, 1000.0, 0.0) == pytest.approx(15.0)


def test_stage_ecl_by_stage():
    horizon = 24
    cum = np.tile(1 - (1 - 0.01) ** np.arange(1, horizon + 1), (3, 1))  # 1% monthly hazard
    lgd = np.array([0.6, 0.6, 0.6])
    ead = np.array([10_000.0, 10_000.0, 10_000.0])
    ecl = stage_ecl(np.array([1, 2, 3]), cum, lgd, ead, np.zeros(3))
    assert ecl[0] == pytest.approx(0.6 * 10_000 * (1 - 0.99**12))
    assert ecl[1] == pytest.approx(0.6 * 10_000 * (1 - 0.99**24))
    assert ecl[2] == pytest.approx(6_000.0)
    assert ecl[0] < ecl[1] < ecl[2]


def test_probability_weighted_ecl():
    scen = [Scenario("base", 0.5, 0, 1), Scenario("up", 0.2, -1, 1), Scenario("down", 0.3, 2, 1)]
    assert probability_weighted({"base": 10.0, "up": 8.0, "down": 20.0}, scen) == pytest.approx(12.6)


def test_shift_pd_identity_and_monotone():
    cum = np.array([0.01, 0.02, 0.05, 0.10])
    assert shift_pd(cum, 0.0, 0.35) == pytest.approx(cum)
    down, up = shift_pd(cum, 2.0, 0.35), shift_pd(cum, -1.0, 0.35)
    assert (down > cum).all() and (up < cum).all()
    assert (np.diff(down) > 0).all()


def test_exposure_at_default_ccf():
    ead = exposure_at_default(np.array([40_000.0, 40_000.0]), np.array([100_000.0, 100_000.0]), np.array([0.5, 0.5]), np.array([1, 3]))
    assert ead.tolist() == [70_000.0, 40_000.0]


def test_account_curve_matches_scorecard_pd_at_12m():
    roll = pd.DataFrame(
        [[0.98, 0.02, 0, 0], [0.5, 0, 0.5, 0], [0.3, 0, 0, 0.7], [0, 0, 0, 1]],
        index=["current", "30dpd", "60dpd", "default"],
        columns=["current", "30dpd", "60dpd", "default"],
    )
    base = cumulative_default_curve(roll, 36)
    assert (np.diff(base, axis=1) >= -1e-12).all()
    assert base[2, 0] == pytest.approx(0.7)
    pd12 = np.array([0.02, 0.15, 0.6])
    curves = account_pd_curves(pd12, np.array([0, 1, 2]), base)
    assert curves[:, 11] == pytest.approx(pd12)
    assert (curves[:, -1] >= curves[:, 11]).all()


def test_credibility_blend():
    assert credibility_blend(0.30, 0.10, 50, 50) == pytest.approx(0.20)
    assert credibility_blend(float("nan"), 0.10, 0, 50) == pytest.approx(0.10)
