"""Evaluator energy sanity, model-tagged output, and final_model regression tests."""

import hashlib
import json
from pathlib import Path

import pytest

from digital_twin.cooling_env import CoolingEnv
from evaluation.evaluate import (
    FixedController,
    PIDAdapter,
    PIDAntiWindupAdapter,
    PPOAdapter,
    aggregate_scenario_metrics,
    evaluate_workload,
    run_episode,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = str(PROJECT_ROOT / "configs" / "system_config.yaml")
MODEL_PATH = PROJECT_ROOT / "rl" / "models" / "final_model.zip"


def test_evaluator_energy_sanity_identity():
    env = CoolingEnv(config_path=CONFIG_PATH)
    env.set_grid("india")
    opts = {"initial_temp": 75.0, "workload": "cyclic"}

    for ctrl in (FixedController(), PIDAdapter(), PIDAntiWindupAdapter()):
        records, full_m, _, sanity_ok = run_episode(env, ctrl, seed=0, options=opts, steps=1000)
        assert sanity_ok is True
        assert len(records) == 1000
        expected_total = (env.base_power_kw * 1000.0 / 3600.0) + full_m["pumpfan_energy_kwh"]
        assert abs(full_m["total_energy_kwh"] - expected_total) < 1e-8


def test_evaluate_workload_includes_model_name_in_filename_and_metadata(tmp_path):
    env = CoolingEnv(config_path=CONFIG_PATH)
    env.set_grid("india")
    evaluate_workload(
        env=env,
        grid="india",
        workload="constant",
        controllers=[FixedController(), PIDAdapter(), PIDAntiWindupAdapter()],
        has_ppo=False,
        logs_dir=tmp_path,
    )
    out_file = tmp_path / "eval_india_constant_baselines.json"
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["metadata"]["model_name"] == "baselines"
    pid_data = data["controllers"]["PID"]
    assert "full_std" in pid_data and "ss_std" in pid_data
    assert set(pid_data["full_std"].keys()) == set(pid_data["full_mean"].keys())


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="final_model.zip not present")
def test_final_model_metadata_sha256_and_version():
    meta_path = MODEL_PATH.with_name(f"{MODEL_PATH.stem}_metadata.json")
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert isinstance(meta.get("version"), str) and meta["version"]
    actual_sha256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    assert meta["sha256"] == actual_sha256


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="final_model.zip not present")
def test_final_model_regression_cyclic_seeds_0_to_4():
    ppo = PPOAdapter(str(MODEL_PATH), name="PPO")
    env = CoolingEnv(config_path=CONFIG_PATH)
    opts_list = [(s, {"initial_temp": 75.0, "workload": "cyclic"}) for s in range(5)]

    results = {}
    for grid in ("india", "coal", "solar"):
        env.set_grid(grid)
        full_metrics = []
        for seed, opts in opts_list:
            _, fm, _, ok = run_episode(env, ppo, seed=seed, options=opts, steps=1000)
            assert ok is True
            full_metrics.append(fm)
        results[grid] = aggregate_scenario_metrics(full_metrics)

    india = results["india"]
    assert round(india["total_energy_kwh"], 4) == 0.1348
    assert round(india["pumpfan_energy_kwh"], 4) == 0.0098
    assert round(india["pct_time_within_band"], 2) == 96.80
    assert round(india["overheat_steps"], 1) == 32.0

    assert round(results["coal"]["pumpfan_energy_kwh"], 4) == 0.0090
    assert round(results["solar"]["pumpfan_energy_kwh"], 4) == 0.0115
