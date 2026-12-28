"""Physics sanity, Gymnasium contract, reward bookkeeping, and reset tests for CoolingEnv."""

from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

from digital_twin.cooling_env import CoolingEnv

CONFIG_PATH = str(Path(__file__).resolve().parent.parent / "configs" / "system_config.yaml")


def test_gymnasium_env_checker():
    env = CoolingEnv(config_path=CONFIG_PATH)
    check_env(env, skip_render_check=True)


def test_spaces_contain_after_reset_and_step():
    env = CoolingEnv(config_path=CONFIG_PATH)
    obs, _ = env.reset(seed=0, options={"initial_temp": 75.0, "workload": "cyclic"})
    assert env.observation_space.contains(obs)
    for _ in range(25):
        action = env.action_space.sample()
        assert env.action_space.contains(action)
        obs, _, terminated, truncated, _ = env.step(action)
        assert env.observation_space.contains(obs)
        if terminated or truncated:
            break


def test_out_of_range_actions_are_clipped():
    env = CoolingEnv(config_path=CONFIG_PATH)
    env.reset(seed=0, options={"initial_temp": 75.0, "workload": "constant"})
    obs, _, _, _, info = env.step(np.array([-5.0, 3.5], dtype=np.float32))
    assert info["pump_speed"] == 0.0
    assert info["fan_speed"] == 1.0
    assert env.observation_space.contains(obs)


def test_step_after_termination_does_not_crash():
    env = CoolingEnv(config_path=CONFIG_PATH)
    env.reset(seed=0, options={"initial_temp": 89.9, "workload": "constant", "heat_load_w": 800.0})
    zero_action = np.array([0.0, 0.0], dtype=np.float32)
    terminated = False
    for _ in range(20):
        obs, reward, terminated, _, info = env.step(zero_action)
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        if terminated:
            break
    assert terminated is True

    # Stepping again after termination must not raise or emit NaN/Inf
    obs2, reward2, terminated2, _, info2 = env.step(zero_action)
    assert env.observation_space.contains(obs2)
    assert np.isfinite(reward2)
    assert terminated2 is True
    assert info2["reward_terminal"] == -50.0


def test_reward_components_sum_to_reward():
    env = CoolingEnv(config_path=CONFIG_PATH)
    env.reset(seed=0, options={"initial_temp": 75.0, "workload": "constant", "heat_load_w": 450.0})
    for _ in range(20):
        _, reward, terminated, _, info = env.step(np.array([0.4, 0.3], dtype=np.float32))
        total = (
            info["reward_energy"]
            + info["reward_carbon"]
            + info["reward_comfort"]
            + info["reward_terminal"]
        )
        assert np.isclose(total, reward, atol=1e-12)
        assert info["reward_terminal"] == 0.0
        assert not terminated

    # Also verify on a terminal step
    env.reset(seed=0, options={"initial_temp": 89.9, "workload": "constant", "heat_load_w": 800.0})
    for _ in range(20):
        _, reward, terminated, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        total = (
            info["reward_energy"]
            + info["reward_carbon"]
            + info["reward_comfort"]
            + info["reward_terminal"]
        )
        assert np.isclose(total, reward, atol=1e-12)
        if terminated:
            assert info["reward_terminal"] == -50.0
            break
    assert terminated is True


def test_zero_cooling_heats_up():
    env = CoolingEnv(config_path=CONFIG_PATH)
    env.reset(seed=0, options={"initial_temp": 60.0, "workload": "constant", "heat_load_w": 450.0})
    t0 = env.current_temp
    for _ in range(50):
        env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert env.current_temp > t0


def test_full_cooling_cools_down():
    env = CoolingEnv(config_path=CONFIG_PATH)
    env.reset(seed=0, options={"initial_temp": 75.0, "workload": "constant", "heat_load_w": 450.0})
    t0 = env.current_temp
    for _ in range(50):
        env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert env.current_temp < t0


def test_grid_switching_changes_co2_not_energy():
    def run(grid: str):
        env = CoolingEnv(config_path=CONFIG_PATH)
        env.set_grid(grid)
        env.reset(seed=0, options={"initial_temp": 75.0, "workload": "constant", "heat_load_w": 450.0})
        action = np.array([0.5, 0.5], dtype=np.float32)
        for _ in range(100):
            env.step(action)
        return env.total_energy_kwh, env.total_co2_kg

    e_coal, c_coal = run("coal")
    e_india, c_india = run("india")
    e_solar, c_solar = run("solar")

    assert np.isclose(e_coal, e_india, atol=1e-12)
    assert np.isclose(e_india, e_solar, atol=1e-12)
    assert c_coal > c_india > c_solar


def test_reset_restores_defaults_no_leakage():
    env = CoolingEnv(config_path=CONFIG_PATH)
    default_heat = env.heat_gen_watts
    default_active = env.workload_active_w
    default_duty = env.workload_duty

    env.reset(seed=1, options={"heat_load_w": 900.0, "load_level": 5, "workload": "cyclic"})
    assert env.heat_gen_watts == 900.0
    assert env.workload_active_w == 800.0
    assert env.workload_duty == 0.75

    # Next reset omits heat_load_w and load_level: must restore config defaults
    env.reset(seed=2, options={"workload": "constant"})
    assert env.heat_gen_watts == default_heat
    assert env.workload_active_w == default_active
    assert env.workload_duty == default_duty
