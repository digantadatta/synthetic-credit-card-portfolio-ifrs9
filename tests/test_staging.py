import numpy as np

from ccportfolio.ifrs9.staging import assign_stage


def test_stage_rules():
    dpd = np.array([0, 0, 0, 30, 60, 90, 150, 0])
    pd_now = np.array([0.010, 0.030, 0.012, 0.010, 0.010, 1.0, 1.0, 0.0105])
    pd_orig = np.array([0.010, 0.010, 0.004, 0.010, 0.010, 0.010, 0.010, 0.004])
    stage, reason = assign_stage(dpd, pd_now, pd_orig, 30, 90, 2.5, 0.01)
    # 0: unchanged -> 1; 1: 3x and +2pp -> 2; 2: 3x but only +0.8pp -> 1;
    # 3/4: 30+ DPD backstop -> 2; 5/6: 90+ DPD -> 3; 7: 2.6x and +0.65pp -> 1
    assert stage.tolist() == [1, 2, 1, 2, 2, 3, 3, 1]
    assert reason.tolist() == [
        "performing", "pd_deterioration", "performing", "30dpd_backstop",
        "30dpd_backstop", "90dpd_default", "90dpd_default", "performing",
    ]


def test_default_overrides_backstop_and_pd():
    stage, reason = assign_stage(np.array([90]), np.array([0.001]), np.array([0.5]))
    assert stage[0] == 3 and reason[0] == "90dpd_default"


def test_ratio_boundary_is_inclusive():
    stage, _ = assign_stage(np.array([0]), np.array([0.05]), np.array([0.02]), pd_ratio_threshold=2.5, pd_abs_threshold=0.01)
    assert stage[0] == 2


def test_portfolio_stages_consistent_with_dpd(ecl_result):
    a = ecl_result.accounts
    assert (a.loc[a["dpd_days"] >= 90, "stage"] == 3).all()
    assert (a.loc[(a["dpd_days"] >= 30) & (a["dpd_days"] < 90), "stage"] == 2).all()
    assert (a.loc[a["stage"] == 1, "dpd_days"] == 0).all()
