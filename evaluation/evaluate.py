"""
Comprehensive, standardized evaluation protocol for cooling digital twin controllers.
Benchmarks Fixed-Full, PID, and PPO controllers across identical thermal scenarios
under both constant and cyclic dynamic workloads.
"""

import os
import sys
import csv
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
from stable_baselines3 import PPO

# Resolve repository root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from digital_twin.cooling_env import CoolingEnv
from controllers.pid_baseline import PIDController, PIDAntiWindup

# Ensure clean utf-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("evaluate")


class FixedController:
    """Fixed full-capacity controller running pump and fan continuously at 100%."""
    
    def __init__(self, pump: float = 1.0, fan: float = 1.0, name: str = "Fixed-Full") -> None:
        self.pump = float(pump)
        self.fan = float(fan)
        self.name = name

    def reset(self) -> None:
        """Stateless reset."""
        pass

    def predict(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Return fixed full actuator speeds [1.0, 1.0]."""
        return np.array([self.pump, self.fan], dtype=np.float32)


class PIDAdapter:
    """Adapter wrapping PIDController into the standardized evaluation interface."""
    
    def __init__(
        self,
        Kp: float = 5.0,
        Ki: float = 0.1,
        Kd: float = 2.0,
        setpoint: float = 60.0,
        name: str = "PID"
    ) -> None:
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self.name = name
        self.controller = PIDController(Kp=self.Kp, Ki=self.Ki, Kd=self.Kd, setpoint=self.setpoint)

    def reset(self) -> None:
        """Instantiate a fresh controller per episode to eliminate history bleed."""
        self.controller = PIDController(Kp=self.Kp, Ki=self.Ki, Kd=self.Kd, setpoint=self.setpoint)

    def predict(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Calculate PID output and clip to actuator bounds."""
        current_temp = float(obs[0])
        output = self.controller.compute(current_temp, dt=1.0)
        pump = float(np.clip(output / 100.0, 0.0, 1.0))
        fan = float(np.clip(output / 150.0, 0.0, 1.0))
        return np.array([pump, fan], dtype=np.float32)


class PIDAntiWindupAdapter:
    """Adapter wrapping PIDAntiWindup into the standardized evaluation interface."""
    
    def __init__(
        self,
        Kp: float = 5.0,
        Ki: float = 0.1,
        Kd: float = 2.0,
        setpoint: float = 60.0,
        name: str = "PID-AW"
    ) -> None:
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self.name = name
        self.controller = PIDAntiWindup(Kp=self.Kp, Ki=self.Ki, Kd=self.Kd, setpoint=self.setpoint)

    def reset(self) -> None:
        """Instantiate a fresh anti-windup controller per episode."""
        self.controller = PIDAntiWindup(Kp=self.Kp, Ki=self.Ki, Kd=self.Kd, setpoint=self.setpoint)

    def predict(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Calculate anti-windup PID output and clip to actuator bounds."""
        current_temp = float(obs[0])
        output = self.controller.compute(current_temp, dt=1.0)
        pump = float(np.clip(output / 100.0, 0.0, 1.0))
        fan = float(np.clip(output / 150.0, 0.0, 1.0))
        return np.array([pump, fan], dtype=np.float32)


class PPOAdapter:
    """Adapter wrapping trained Stable-Baselines3 PPO agent."""

    def __init__(self, model_path: str, name: str = "PPO") -> None:
        self.name = name
        self.model_path = model_path
        logger.info("Loading PPO model from %s", model_path)
        self.model = load_ppo_model(model_path, device="cpu")

    def reset(self) -> None:
        """PPO policy evaluation reset."""
        pass

    def predict(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Evaluate deterministic PPO control policy."""
        action, _ = self.model.predict(obs, deterministic=True)
        return np.array(action, dtype=np.float32)


def load_ppo_model(model_path: str, device: str = "cpu") -> PPO:
    """
    Loads a Stable-Baselines3 PPO checkpoint with a cross-version fallback.

    Models pickled on one Python minor version (e.g. 3.14) may fail to unpickle
    schedule callables on another (e.g. 3.12). In that case, retry with safe
    constant custom_objects for inference.
    """
    try:
        return PPO.load(model_path, device=device)
    except Exception as exc:
        logger.warning(
            "Standard PPO.load failed (%s); retrying with custom_objects for cross-version inference.",
            exc,
        )
        return PPO.load(
            model_path,
            device=device,
            custom_objects={
                "lr_schedule": lambda _: 0.0,
                "clip_range": lambda _: 0.1,
            },
        )


def compute_metrics(records: List[Dict[str, Any]], emission_factor: float) -> Dict[str, float]:
    """
    Compute rigorous evaluation metrics exclusively from step records.
    
    Args:
        records: Step-by-step telemetry dictionaries.
        emission_factor: Grid carbon emission factor in kg CO2/kWh.
        
    Returns:
        Dictionary of computed performance metrics.
    """
    if not records:
        return {
            "total_energy_kwh": 0.0,
            "pumpfan_energy_kwh": 0.0,
            "total_co2_kg": 0.0,
            "pumpfan_co2_kg": 0.0,
            "avg_temp": 0.0,
            "max_temp": 0.0,
            "temp_std": 0.0,
            "pct_time_within_band": 0.0,
            "overheat_steps": 0,
        }

    total_energy_kwh = float(sum(r["energy_kwh"] for r in records))
    pumpfan_energy_kwh = float(sum((r["pump_power_kw"] + r["fan_power_kw"]) / 3600.0 for r in records))
    total_co2_kg = float(sum(r["co2_kg"] for r in records))
    pumpfan_co2_kg = float(pumpfan_energy_kwh * emission_factor)

    temps = [r["temp"] for r in records]
    avg_temp = float(np.mean(temps))
    max_temp = float(np.max(temps))
    temp_std = float(np.std(temps))

    within_band_count = sum(1 for t in temps if abs(t - 60.0) <= 5.0)
    pct_time_within_band = float((within_band_count / len(temps)) * 100.0)
    overheat_steps = int(sum(1 for t in temps if t > 65.0))

    return {
        "total_energy_kwh": total_energy_kwh,
        "pumpfan_energy_kwh": pumpfan_energy_kwh,
        "total_co2_kg": total_co2_kg,
        "pumpfan_co2_kg": pumpfan_co2_kg,
        "avg_temp": avg_temp,
        "max_temp": max_temp,
        "temp_std": temp_std,
        "pct_time_within_band": pct_time_within_band,
        "overheat_steps": overheat_steps,
    }


def run_episode(
    env: CoolingEnv,
    controller: Any,
    seed: Optional[int] = None,
    options: Optional[Dict[str, Any]] = None,
    steps: int = 1000
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], bool]:
    """
    Executes a single 1000-step scenario under the standardized protocol.
    
    Args:
        env: Raw un-wrapped CoolingEnv.
        controller: Evaluation controller instance.
        seed: Random seed for episode reset.
        options: Configuration options dict.
        steps: Total steps to execute.
        
    Returns:
        Tuple of (step_records, full_metrics, steady_state_metrics, sanity_passed).
    """
    controller.reset()
    obs, info = env.reset(seed=seed, options=options)

    records: List[Dict[str, Any]] = []
    terminated_early = False

    for step_num in range(1, steps + 1):
        action = controller.predict(obs, info)
        pump = float(action[0])
        fan = float(action[1])

        obs, reward, terminated, truncated, step_info = env.step(action)

        records.append({
            "step": step_num,
            "temp": float(step_info["current_temp"]),
            "pump": pump,
            "fan": fan,
            "power_kw": float(step_info["total_power_kw"]),
            "energy_kwh": float(step_info["energy_kwh"]),
            "co2_kg": float(step_info["co2_kg"]),
            "pump_power_kw": float(step_info["pump_power_kw"]),
            "fan_power_kw": float(step_info["fan_power_kw"]),
            "heat_load_w": float(step_info.get("heat_load_w", 450.0))
        })

        if terminated or truncated:
            if step_num < steps:
                terminated_early = True
                logger.warning(
                    "Controller %s terminated early at step %d with temp %.2fC",
                    controller.name, step_num, step_info["current_temp"]
                )
                break

    steps_completed = len(records)
    emission_factor = float(env.emission_factor)

    # Full episode metrics
    full_metrics = compute_metrics(records, emission_factor)
    full_metrics["terminated_early"] = float(1.0 if terminated_early else 0.0)
    full_metrics["steps_completed"] = int(steps_completed)

    # Steady state metrics (last 500 steps)
    ss_slice = records[500:] if steps_completed >= 500 else records
    ss_metrics = compute_metrics(ss_slice, emission_factor)
    ss_metrics["steps_completed"] = int(len(ss_slice))

    # Sanity assertion per episode
    base_power_kw = float(env.base_power_kw)
    expected_energy = (base_power_kw * steps_completed / 3600.0) + full_metrics["pumpfan_energy_kwh"]
    energy_discrepancy = abs(full_metrics["total_energy_kwh"] - expected_energy)
    sanity_passed = (energy_discrepancy < 1e-8) and (steps_completed == steps)

    if not sanity_passed:
        logger.error(
            "Sanity assertion FAILED for %s: discrepancy=%.2e, steps=%d",
            controller.name, energy_discrepancy, steps_completed
        )

    return records, full_metrics, ss_metrics, sanity_passed


def aggregate_scenario_metrics(metrics_list: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute arithmetic mean of metrics across scenarios."""
    agg: Dict[str, float] = {}
    if not metrics_list:
        return agg

    keys = metrics_list[0].keys()
    for k in keys:
        values = [m[k] for m in metrics_list]
        agg[k] = float(np.mean(values))
    return agg


def aggregate_scenario_std(metrics_list: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute population standard deviation of metrics across scenarios."""
    agg: Dict[str, float] = {}
    if not metrics_list:
        return agg

    keys = metrics_list[0].keys()
    for k in keys:
        values = [m[k] for m in metrics_list]
        agg[k] = float(np.std(values))
    return agg


def resolve_model_path(grid: str, model_arg: Optional[str]) -> Optional[str]:
    """Finds appropriate PPO model path or returns None if evaluating baselines only."""
    if model_arg:
        p = Path(model_arg)
        if p.exists():
            return str(p)
        logger.warning("Specified model path does not exist: %s", model_arg)
        return None

    candidates = [
        PROJECT_ROOT / "rl" / "models" / "final_model.zip",
        PROJECT_ROOT / "rl" / "models" / f"ppo_cooling_{grid}.zip",
        PROJECT_ROOT / "rl" / "models" / f"ppo_cooling_{grid}",
        PROJECT_ROOT / "rl" / "models" / f"ppo_v2_{grid}_cyclic.zip",
        PROJECT_ROOT / "rl" / "models" / f"ppo_v2_{grid}_constant.zip",
        PROJECT_ROOT / "rl" / "models" / "ppo_cooling_india.zip",
        PROJECT_ROOT / "rl" / "models" / "ppo_cooling_india",
        PROJECT_ROOT / "rl" / "models" / "pretrained_cooling.zip",
        PROJECT_ROOT / "rl" / "models" / "pretrained_cooling",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def print_compact_table(
    grid: str,
    workload: str,
    controllers_data: Dict[str, Dict[str, Any]],
    has_ppo: bool,
    cross_grid_line: Optional[str] = None
) -> None:
    """Prints compact terminal benchmark comparison table (full-episode mean only)."""
    print("\n" + "=" * 118)
    print(f" COOLING SYSTEM DIGITAL TWIN EVALUATION — GRID: {grid.upper()} | WORKLOAD: {workload.upper()}")
    if workload == "constant":
        print(" Protocol: 3 Constant Scenarios (Start temps: 65°C, 75°C, 85°C) | 1000 steps")
    else:
        print(" Protocol: 5 Cyclic Scenarios (Seeds: 0, 1, 2, 3, 4 | Start temp: 75°C) | 1000 steps")
    print("=" * 118)

    headers = ["Metric", "Fixed-Full", "PID", "PID-AW"]
    if has_ppo:
        headers.extend(["PPO", "PPO vs Fixed", "PPO vs PID"])

    col_widths = [26, 18, 18, 18]
    if has_ppo:
        col_widths.extend([18, 17, 17])

    def format_row(cols: List[str]) -> str:
        parts = []
        for text, w in zip(cols, col_widths):
            parts.append(f"{text:<{w}}")
        return " | ".join(parts)

    divider = "-+-".join("-" * w for w in col_widths)

    print(format_row(headers))
    print(divider)

    metric_configs = [
        ("Total Energy (kWh)", "total_energy_kwh", "kwh"),
        ("Pump/Fan Energy (kWh)", "pumpfan_energy_kwh", "kwh"),
        ("Total CO2 (kg)", "total_co2_kg", "co2"),
        ("Avg Temp (°C)", "avg_temp", "temp"),
        ("Temp Std Dev (°C)", "temp_std", "temp"),
        ("% Time in Band", "pct_time_within_band", "pct"),
        ("Overheat Steps (T>65°C)", "overheat_steps", "steps"),
    ]

    def fmt_val(val: float, mtype: str, std: Optional[float] = None, show_std: bool = False) -> str:
        if "kwh" in mtype or "co2" in mtype:
            return f"{val:.4f} +/- {std:.4f}" if (show_std and std is not None) else f"{val:.4f}"
        if mtype == "steps":
            return f"{val:.1f}"
        if mtype == "pct" and show_std and std is not None:
            return f"{val:.2f} +/- {std:.2f}"
        return f"{val:.2f}"

    show_std_keys = {"total_energy_kwh", "pct_time_within_band"}

    for label, metric_key, mtype in metric_configs:
        fixed_val = controllers_data["Fixed-Full"]["full_mean"][metric_key]
        pid_val = controllers_data["PID"]["full_mean"][metric_key]
        pid_aw_val = controllers_data["PID-AW"]["full_mean"][metric_key]
        with_std = metric_key in show_std_keys

        fixed_str = fmt_val(fixed_val, mtype, controllers_data["Fixed-Full"].get("full_std", {}).get(metric_key), with_std)
        pid_str = fmt_val(pid_val, mtype, controllers_data["PID"].get("full_std", {}).get(metric_key), with_std)
        pid_aw_str = fmt_val(pid_aw_val, mtype, controllers_data["PID-AW"].get("full_std", {}).get(metric_key), with_std)

        row = [label, fixed_str, pid_str, pid_aw_str]

        if has_ppo:
            ppo_val = controllers_data["PPO"]["full_mean"][metric_key]
            ppo_str = fmt_val(ppo_val, mtype, controllers_data["PPO"].get("full_std", {}).get(metric_key), with_std)

            # Percent = (baseline - ppo)/baseline*100 (positive = PPO better)
            # Temperature metrics show absolute difference
            if mtype in ["kwh", "co2"]:
                vs_fixed = ((fixed_val - ppo_val) / fixed_val * 100.0) if fixed_val > 0 else 0.0
                vs_pid = ((pid_val - ppo_val) / pid_val * 100.0) if pid_val > 0 else 0.0
                fixed_comp_str = f"{vs_fixed:+.2f}%"
                pid_comp_str = f"{vs_pid:+.2f}%"
            elif mtype == "steps":
                vs_fixed = ((fixed_val - ppo_val) / fixed_val * 100.0) if fixed_val > 0 else 0.0
                vs_pid = ((pid_val - ppo_val) / pid_val * 100.0) if pid_val > 0 else 0.0
                fixed_comp_str = f"{vs_fixed:+.1f}%"
                pid_comp_str = f"{vs_pid:+.1f}%"
            elif mtype == "pct":
                diff_fixed = ppo_val - fixed_val
                diff_pid = ppo_val - pid_val
                fixed_comp_str = f"{diff_fixed:+.2f} pp"
                pid_comp_str = f"{diff_pid:+.2f} pp"
            else:  # temp
                diff_fixed = ppo_val - fixed_val
                diff_pid = ppo_val - pid_val
                fixed_comp_str = f"{diff_fixed:+.2f}°C"
                pid_comp_str = f"{diff_pid:+.2f}°C"

            row.extend([ppo_str, fixed_comp_str, pid_comp_str])

        print(format_row(row))
    print(divider)

    if cross_grid_line:
        print(cross_grid_line)

    print("\nNOTE: All physical parameters are assumed, not measured from real hardware.\n")


def evaluate_workload(
    env: CoolingEnv,
    grid: str,
    workload: str,
    controllers: List[Any],
    has_ppo: bool,
    logs_dir: Path
) -> Dict[str, Any]:
    """Evaluates controllers on a specific workload (constant or cyclic)."""
    nominal_heat_load = float(env.heat_gen_watts)
    controllers_data: Dict[str, Dict[str, Any]] = {}

    if workload == "constant":
        scenario_keys = ["65", "75", "85"]
        scenario_params = [(None, {"initial_temp": 65.0, "workload": "constant", "heat_load_w": nominal_heat_load}),
                           (None, {"initial_temp": 75.0, "workload": "constant", "heat_load_w": nominal_heat_load}),
                           (None, {"initial_temp": 85.0, "workload": "constant", "heat_load_w": nominal_heat_load})]
    else:  # cyclic (seeds 0..4)
        scenario_keys = ["seed_0", "seed_1", "seed_2", "seed_3", "seed_4"]
        scenario_params = [(s, {"initial_temp": 75.0, "workload": "cyclic"}) for s in range(5)]

    for ctrl in controllers:
        scenario_results: Dict[str, Any] = {}
        full_list: List[Dict[str, Any]] = []
        ss_list: List[Dict[str, Any]] = []
        all_passed = True

        for idx, (seed_val, opts) in enumerate(scenario_params):
            records, full_m, ss_m, sanity_ok = run_episode(
                env=env,
                controller=ctrl,
                seed=seed_val,
                options=opts,
                steps=1000
            )

            if not sanity_ok:
                all_passed = False

            full_list.append(full_m)
            ss_list.append(ss_m)
            scenario_results[scenario_keys[idx]] = {
                "full_episode": full_m,
                "steady_state": ss_m,
                "sanity_passed": sanity_ok
            }

            # Save trajectory: for constant start=75, or for cyclic seed=0
            save_traj = (workload == "constant" and opts.get("initial_temp") == 75.0) or (workload == "cyclic" and seed_val == 0)
            if save_traj:
                traj_filename = f"trajectory_{ctrl.name}_{grid}.csv"
                traj_path = logs_dir / traj_filename
                with open(traj_path, mode="w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=["step", "temp", "pump", "fan", "power_kw", "co2_kg"]
                    )
                    writer.writeheader()
                    for r in records:
                        writer.writerow({
                            "step": r["step"],
                            "temp": round(r["temp"], 4),
                            "pump": round(r["pump"], 4),
                            "fan": round(r["fan"], 4),
                            "power_kw": round(r["power_kw"], 4),
                            "co2_kg": round(r["co2_kg"], 8)
                        })

        controllers_data[ctrl.name] = {
            "scenarios": scenario_results,
            "full_mean": aggregate_scenario_metrics(full_list),
            "full_std": aggregate_scenario_std(full_list),
            "ss_mean": aggregate_scenario_metrics(ss_list),
            "ss_std": aggregate_scenario_std(ss_list),
            "all_sanity_passed": all_passed
        }

    # Cross-grid PPO pump/fan energy comparison
    cross_grid_line = None
    if has_ppo:
        ppo_ctrl = next((c for c in controllers if c.name == "PPO"), None)
        if ppo_ctrl:
            orig_grid = env.grid_type
            grid_energies = {}
            for other_g in ["coal", "solar"]:
                env.set_grid(other_g)
                energies = []
                for seed_val, opts in scenario_params:
                    _, full_m, _, _ = run_episode(env=env, controller=ppo_ctrl, seed=seed_val, options=opts, steps=1000)
                    energies.append(full_m["pumpfan_energy_kwh"])
                grid_energies[other_g] = float(np.mean(energies))
            env.set_grid(orig_grid)

            this_pf = controllers_data["PPO"]["full_mean"]["pumpfan_energy_kwh"]
            coal_pf = grid_energies["coal"]
            solar_pf = grid_energies["solar"]
            ratio = (coal_pf / solar_pf) if solar_pf > 0 else 0.0
            cross_grid_line = (
                f"PPO pump/fan energy on {grid.upper()} ({this_pf:.4f} kWh) vs other grids: "
                f"Coal = {coal_pf:.4f} kWh, Solar = {solar_pf:.4f} kWh (Coal/Solar ratio = {ratio:.2f}x)"
            )

    # Print compact table (full-episode mean only)
    print_compact_table(grid, workload, controllers_data, has_ppo, cross_grid_line)

    # Resolve model identifier for non-overwriting output filenames and metadata
    ppo_ctrl = next((c for c in controllers if c.name == "PPO"), None)
    if ppo_ctrl is not None and hasattr(ppo_ctrl, "model_path"):
        model_path_obj = Path(ppo_ctrl.model_path)
        model_tag = model_path_obj.stem
        try:
            model_path_meta = str(model_path_obj.resolve().relative_to(PROJECT_ROOT))
        except ValueError:
            model_path_meta = str(model_path_obj)
    else:
        model_tag = "baselines"
        model_path_meta = None

    # Save JSON (retaining steady-state in JSON, including model name in filename & metadata)
    eval_json_data = {
        "metadata": {
            "grid": grid,
            "workload": workload,
            "model_name": model_tag,
            "model_path": model_path_meta,
            "emission_factor_kg_per_kwh": float(env.emission_factor),
            "nominal_heat_load_w": nominal_heat_load,
            "episode_steps": 1000,
            "scenarios": scenario_keys,
            "physical_parameters_assumed": True,
            "disclaimer": "All physical parameters are assumed engineering models and not measured from real hardware."
        },
        "controllers": controllers_data
    }

    safe_tag = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in model_tag)
    json_path = logs_dir / f"eval_{grid}_{workload}_{safe_tag}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(eval_json_data, f, indent=4)
    logger.info("Saved evaluation JSON to %s", json_path)

    return eval_json_data


def evaluate_grid(
    grid: str,
    workload_mode: str = "both",
    model_path: Optional[str] = None,
    no_model: bool = False,
    config_path: Optional[str] = None
) -> None:
    """Executes evaluation across requested workloads for a grid."""
    cfg = config_path or str(PROJECT_ROOT / "configs" / "system_config.yaml")
    env = CoolingEnv(config_path=cfg)
    env.set_grid(grid)

    controllers: List[Any] = [
        FixedController(pump=1.0, fan=1.0, name="Fixed-Full"),
        PIDAdapter(Kp=5.0, Ki=0.1, Kd=2.0, setpoint=60.0, name="PID"),
        PIDAntiWindupAdapter(Kp=5.0, Ki=0.1, Kd=2.0, setpoint=60.0, name="PID-AW")
    ]

    has_ppo = False
    if not no_model:
        resolved_path = resolve_model_path(grid, model_path)
        if resolved_path:
            try:
                controllers.append(PPOAdapter(model_path=resolved_path, name="PPO"))
                has_ppo = True
            except Exception as e:
                logger.warning("Could not load PPO model from %s: %s. Evaluating baselines only.", resolved_path, e)
        else:
            logger.info("No PPO model found or specified for grid '%s'. Evaluating baselines only.", grid)

    logs_dir = PROJECT_ROOT / "data" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    workloads = ["constant", "cyclic"] if workload_mode == "both" else [workload_mode]
    for wl in workloads:
        evaluate_workload(
            env=env,
            grid=grid,
            workload=wl,
            controllers=controllers,
            has_ppo=has_ppo,
            logs_dir=logs_dir
        )


def parse_args() -> argparse.Namespace:
    """Parse evaluation command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate cooling twin controllers under standardized protocol.")
    parser.add_argument(
        "--grid",
        default="india",
        choices=["india", "coal", "solar", "all"],
        help="Target power grid scenario (default: india)"
    )
    parser.add_argument(
        "--workload",
        default="both",
        choices=["constant", "cyclic", "both"],
        help="Workload pattern to evaluate (default: both)"
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional path to trained PPO model file."
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Evaluate baselines only (Fixed-Full and PID)."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to system_config.yaml"
    )
    return parser.parse_args()


def main() -> None:
    """CLI Entry point."""
    args = parse_args()
    grids = ["india", "coal", "solar"] if args.grid == "all" else [args.grid]

    for g in grids:
        evaluate_grid(
            grid=g,
            workload_mode=args.workload,
            model_path=args.model_path,
            no_model=args.no_model,
            config_path=args.config
        )


if __name__ == "__main__":
    main()
