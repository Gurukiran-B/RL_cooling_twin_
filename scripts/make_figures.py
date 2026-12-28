from pathlib import Path
import csv
import glob
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO
from digital_twin.cooling_env import CoolingEnv
from controllers.pid_baseline import PIDController, PIDAntiWindup

FIGURES = ROOT / "docs" / "figures"
DPI = 150


def setup_figure(width=10, height=6):
    fig, ax = plt.subplots(figsize=(width, height), facecolor="white")
    ax.set_facecolor("white")
    return fig, ax


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(14, 8), facecolor="white")
    ax.set_facecolor("white")
    ax.axis("off")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    boxes = [
        (0.3, 5.8, 2.0, 1.0, "configs/system_config.yaml"),
        (3.0, 5.4, 3.1, 1.8,
         "Simulated cooling model\nHeat balance\nPump/fan power\nCO2 = energy x emission factor"),
        (6.8, 5.8, 2.2, 1.0, "Gymnasium environment"),
        (9.7, 5.4, 2.1, 1.8,
         "PPO agent\n6 observations:\ntemperature, dT/dt,\nlast pump, last fan,\npower, emission factor"),
        (12.5, 5.8, 1.2, 1.0, "Pump/fan\nspeed\n0 to 1"),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="#f7f7f7", ec="#333333", lw=1.5))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)
    arrow_props = dict(arrowstyle="-|>", color="#333333", lw=1.5)
    ax.annotate("", xy=(3.0, 6.3), xytext=(2.3, 6.3), arrowprops=arrow_props)
    ax.annotate("", xy=(6.8, 6.3), xytext=(6.1, 6.3), arrowprops=arrow_props)
    ax.annotate("", xy=(9.7, 6.3), xytext=(9.0, 6.3), arrowprops=arrow_props)
    ax.annotate("", xy=(12.5, 6.3), xytext=(11.8, 6.3), arrowprops=arrow_props)
    ax.annotate("", xy=(4.5, 5.4), xytext=(12.9, 5.8),
                arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.5,
                                connectionstyle="arc3,rad=-0.35"))
    ax.annotate("Evaluation vs\nFixed-Full, PID,\nPID with anti-windup",
                xy=(3.0, 2.7), xycoords="data", ha="center", va="center",
                fontsize=10, bbox=dict(boxstyle="round,pad=0.4", fc="#f7f7f7", ec="#333333"))
    ax.annotate("Streamlit dashboard",
                xy=(8.0, 2.7), xycoords="data", ha="center", va="center",
                fontsize=10, bbox=dict(boxstyle="round,pad=0.4", fc="#f7f7f7", ec="#333333"))
    ax.annotate("", xy=(3.0, 3.2), xytext=(7.7, 5.4),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.3))
    ax.annotate("", xy=(8.0, 3.2), xytext=(8.9, 5.4),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.3))
    ax.add_patch(plt.Rectangle((3.0, 0.6), 8.0, 0.8, fc="#eeeeee", ec="#999999",
                               lw=1.5, linestyle="--"))
    ax.text(7.0, 1.0, "future work (not implemented): ESP32 sensors / MQTT",
            ha="center", va="center", fontsize=10, color="#666666")
    save(fig, "architecture.png")


def rl_loop():
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="white")
    ax.set_facecolor("white")
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    labels = [
        (1.0, 3.0, "Observe"),
        (3.4, 4.8, "Choose pump/fan speed"),
        (6.8, 3.0, "Model responds"),
        (3.4, 1.2, "Reward"),
        (8.7, 1.2, "Update policy"),
    ]
    for x, y, text in labels:
        ax.add_patch(plt.Circle((x, y), 0.55, fc="#f7f7f7", ec="#333333", lw=1.5))
        ax.text(x, y, text, ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(3.4, 4.25), xytext=(1.5, 3.45),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5))
    ax.annotate("", xy=(6.25, 3.45), xytext=(3.95, 4.25),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5))
    ax.annotate("", xy=(3.95, 1.55), xytext=(6.25, 2.55),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5))
    ax.annotate("", xy=(1.55, 2.45), xytext=(3.0, 1.55),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5))
    ax.annotate("", xy=(8.15, 1.55), xytext=(3.95, 1.55),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5,
                                connectionstyle="arc3,rad=-0.25"))
    save(fig, "rl_loop.png")


def find_eval(grid):
    matches = sorted((ROOT / "data" / "logs").glob(f"eval_{grid}_cyclic*.json"))
    if not matches:
        print(f"SKIP results for {grid}: eval JSON missing")
        return None
    return matches[0]


def results_band():
    path = find_eval("india")
    if path is None:
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    names = ["Fixed-Full", "PID", "PID-AW", "PPO"]
    values = [data["controllers"][name]["full_mean"]["pct_time_within_band"] for name in names]
    fig, ax = setup_figure(9, 5)
    ax.bar(names, values, color=["#777777", "#777777", "#777777", "#d97757"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Time in 55-65 C band (%)")
    ax.set_xlabel("Controller")
    ax.set_title("India grid, cyclic workload")
    ax.grid(axis="y", alpha=0.25)
    for i, value in enumerate(values):
        ax.text(i, value + 1.5, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    save(fig, "results_band.png")


def results_energy_by_grid():
    grids = [("coal", "Coal"), ("india", "India"), ("solar", "Solar")]
    values = []
    for key, label in grids:
        path = find_eval(key)
        if path is None:
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        values.append((label, data["controllers"]["PPO"]["full_mean"]["pumpfan_energy_kwh"]))
    fig, ax = setup_figure(8, 5)
    labels = [x[0] for x in values]
    energy = [x[1] for x in values]
    ax.bar(labels, energy, color="#d97757")
    ax.set_ylabel("PPO pump+fan energy (kWh)")
    ax.set_xlabel("Grid")
    ax.set_title("PPO, cyclic workload")
    ax.grid(axis="y", alpha=0.25)
    for i, value in enumerate(energy):
        ax.text(i, value + max(energy) * 0.03, f"{value:.4f}", ha="center", va="bottom", fontsize=9)
    save(fig, "results_energy_by_grid.png")


def load_ppo():
    path = ROOT / "rl" / "models" / "final_model.zip"
    if not path.exists():
        print("SKIP trajectory figures: final_model.zip missing")
        return None
    try:
        return PPO.load(str(path), device="cpu")
    except Exception:
        return PPO.load(str(path), device="cpu", custom_objects={
            "lr_schedule": lambda _: 0.0,
            "clip_range": lambda _: 0.1,
        })


def run_controller(grid, controller, model=None):
    env = CoolingEnv(config_path=str(ROOT / "configs" / "system_config.yaml"))
    env.set_grid(grid)
    obs, _ = env.reset(seed=0, options={"initial_temp": 75.0, "workload": "cyclic", "load_level": 3})
    temps, pumps, fans = [], [], []
    for _ in range(1000):
        if controller == "PPO":
            action, _ = model.predict(obs, deterministic=True)
        elif controller == "PID-AW":
            from controllers.pid_baseline import PIDAntiWindup
            if not hasattr(run_controller, "_pidaw"):
                run_controller._pidaw = PIDAntiWindup(Kp=5.0, Ki=0.1, Kd=2.0, setpoint=60.0)
            output = run_controller._pidaw.compute(float(obs[0]), dt=1.0)
            action = np.array([np.clip(output / 100.0, 0.0, 1.0),
                               np.clip(output / 150.0, 0.0, 1.0)], dtype=np.float32)
        else:
            action = np.array([1.0, 1.0], dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        temps.append(float(info["current_temp"]))
        pumps.append(float(action[0]))
        fans.append(float(action[1]))
        if terminated or truncated:
            break
    return temps, pumps, fans


def trajectory_india():
    model = load_ppo()
    if model is None:
        return
    for grid in ("india",):
        for name in ("PPO", "PID-AW", "Fixed-Full"):
            if name == "PID-AW":
                run_controller._pidaw = PIDAntiWindup(Kp=5.0, Ki=0.1, Kd=2.0, setpoint=60.0)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, facecolor="white")
    colors = {"PPO": "#d97757", "PID-AW": "#4c78a8", "Fixed-Full": "#777777"}
    for name in ("PPO", "PID-AW", "Fixed-Full"):
        temps, pumps, fans = run_controller("india", name, model)
        x = np.arange(len(temps))
        axes[0].plot(x, temps, label=name, color=colors[name], lw=1.2)
        axes[1].plot(x, pumps, label=name, color=colors[name], lw=1.2)
        axes[2].plot(x, fans, label=name, color=colors[name], lw=1.2)
    axes[0].axhspan(55, 65, color="#e8e8e8", alpha=0.8)
    axes[0].set_ylabel("Temperature (C)")
    axes[1].set_ylabel("Pump speed")
    axes[2].set_ylabel("Fan speed")
    axes[2].set_xlabel("Time step")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(loc="best")
        ax.set_facecolor("white")
    axes[0].set_title("India, cyclic, seed 0, load level 3")
    save(fig, "trajectory_india.png")


def trajectory_coal_vs_solar():
    model = load_ppo()
    if model is None:
        return
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, facecolor="white")
    colors = {"coal": "#777777", "solar": "#d97757"}
    for grid in ("coal", "solar"):
        temps, pumps, fans = run_controller(grid, "PPO", model)
        x = np.arange(len(temps))
        axes[0].plot(x, temps, label=grid.capitalize(), color=colors[grid], lw=1.2)
        axes[1].plot(x, pumps, label=grid.capitalize(), color=colors[grid], lw=1.2)
        axes[2].plot(x, fans, label=grid.capitalize(), color=colors[grid], lw=1.2)
    axes[0].axhspan(55, 65, color="#e8e8e8", alpha=0.8)
    axes[0].set_ylabel("Temperature (C)")
    axes[1].set_ylabel("Pump speed")
    axes[2].set_ylabel("Fan speed")
    axes[2].set_xlabel("Time step")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(loc="best")
        ax.set_facecolor("white")
    axes[0].set_title("PPO: coal vs solar, seed 0, cyclic, load level 3")
    save(fig, "trajectory_coal_vs_solar.png")


def training_curve():
    path = ROOT / "data" / "logs" / "train_final_model.csv"
    if not path.exists():
        print("SKIP training_curve.png: train_final_model.csv missing")
        return
    rewards = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if "avg_reward" in row:
                try:
                    rewards.append(float(row["avg_reward"]))
                except (TypeError, ValueError):
                    pass
    if not rewards:
        print("SKIP training_curve.png: avg_reward data missing")
        return
    window = max(1, len(rewards) // 20)
    rolling = np.convolve(np.asarray(rewards), np.ones(window) / window, mode="valid")
    fig, ax = setup_figure(10, 5)
    ax.plot(np.arange(1, len(rewards) + 1), rewards, color="#bbbbbb", lw=0.8, label="Episode reward")
    ax.plot(np.arange(window, len(rewards) + 1), rolling, color="#d97757", lw=2,
            label=f"Rolling mean ({window} episodes)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Average reward")
    ax.set_title("Final model training reward")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    save(fig, "training_curve.png")


if __name__ == "__main__":
    architecture()
    rl_loop()
    results_band()
    results_energy_by_grid()
    trajectory_india()
    trajectory_coal_vs_solar()
    training_curve()
