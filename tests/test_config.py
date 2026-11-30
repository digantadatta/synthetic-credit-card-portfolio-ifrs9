import pytest

from ccportfolio.config import (
    ConfigError,
    deep_merge,
    load_config,
    load_default_config,
    validate_config,
)
from ccportfolio.ifrs9.scenarios import load_scenarios


def test_default_config_is_valid():
    validate_config(load_default_config())


def test_scenario_weights_sum_to_one():
    cfg = load_default_config()
    weights = [s.weight for s in load_scenarios(cfg)]
    assert sum(weights) == pytest.approx(1.0, abs=1e-12)
    assert all(w >= 0 for w in weights)


def test_bad_scenario_weights_rejected():
    with pytest.raises(ConfigError, match="scenario weights"):
        load_config(overrides={"ifrs9": {"scenarios": {"base": {"weight": 0.9}}}})


def test_bad_segment_shares_rejected():
    with pytest.raises(ConfigError, match="segment shares"):
        load_config(overrides={"generator": {"segments": {"transactor": {"share": 0.9}}}})


def test_backstop_must_be_below_default():
    with pytest.raises(ConfigError):
        load_config(overrides={"ifrs9": {"sicr": {"dpd_backstop": 90}}})


def test_deep_merge_keeps_unrelated_keys():
    merged = deep_merge({"a": {"b": 1, "c": 2}, "d": 3}, {"a": {"b": 10}})
    assert merged == {"a": {"b": 10, "c": 2}, "d": 3}


def test_yaml_override_file(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("seed: 123\ngenerator:\n  n_customers: 50\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg["seed"] == 123
    assert cfg["generator"]["n_customers"] == 50
    assert cfg["generator"]["n_months"] == load_default_config()["generator"]["n_months"]
