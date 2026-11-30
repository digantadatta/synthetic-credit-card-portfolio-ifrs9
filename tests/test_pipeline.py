"""End-to-end IFRS 9 pipeline and CLI smoke tests."""

import numpy as np
import pytest

from ccportfolio.cli import main
from ccportfolio.ifrs9.scenarios import load_scenarios


def test_ecl_outputs_are_consistent(ecl_result, small_cfg):
    a = ecl_result.accounts
    assert (a["ecl_weighted"] >= 0).all()
    assert (a["ead"] >= a["drawn_balance"] - 1e-6).all()
    assert a["pd_12m"].between(0, 1).all() and a["lgd"].between(0, 1).all()
    weighted = sum(s.weight * a[f"ecl_{s.name}"] for s in load_scenarios(small_cfg))
    assert np.allclose(weighted, a["ecl_weighted"])
    tot = ecl_result.summary_by_stage.loc["Total"]
    assert tot["ecl"] == pytest.approx(a["ecl_weighted"].sum())
    assert tot["accounts"] == len(a)


def test_downside_exceeds_base_exceeds_upside(ecl_result):
    sc = ecl_result.scenario_summary.set_index("scenario")["ecl"]
    assert sc["downside"] > sc["base"] > sc["upside"]


def test_coverage_increases_with_stage(ecl_result):
    cov = ecl_result.summary_by_stage["coverage_pct"]
    assert cov["Stage 1"] < cov["Stage 2"] < cov["Stage 3"]


def test_migration_rows_sum_to_one(ecl_result):
    rows = ecl_result.migration_pct.sum(axis=1)
    populated = ecl_result.migration_counts.sum(axis=1) > 0
    assert np.allclose(rows[populated], 1.0)


def test_roll_rate_matrix_is_stochastic(ecl_result):
    m = ecl_result.roll_rates.to_numpy()
    assert np.allclose(m.sum(axis=1), 1.0)
    assert m[-1, -1] == 1.0


def test_pd_model_discriminates(ecl_result):
    assert ecl_result.pd_metrics["auc_test"] > 0.65


def test_cli_end_to_end(tmp_path):
    data, out = tmp_path / "data", tmp_path / "outputs"
    assert main(["--log-level", "WARNING", "generate", "--customers", "400", "--months", "16",
                 "--seed", "3", "--out", str(data), "--format", "both"]) == 0
    assert (data / "monthly_statements.parquet").exists() and (data / "customers.csv").exists()
    assert main(["--log-level", "WARNING", "validate", "--data", str(data)]) == 0
    assert main(["--log-level", "WARNING", "ecl", "--data", str(data), "--out", str(out)]) == 0
    report = (out / "ecl_report.md").read_text(encoding="utf-8")
    assert "ECL by stage" in report and "Stage migration" in report
    assert (out / "figures" / "ecl_by_stage.png").exists()
