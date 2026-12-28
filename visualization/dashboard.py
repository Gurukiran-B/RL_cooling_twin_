"""
Simulation-based Streamlit Dashboard for RL-Driven Carbon-Aware Cooling System.
Monochrome industrial design system with muted coral RL accent.
Standalone application deployable on Hugging Face Spaces.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple

# Resolve repository root and add to sys.path so that local packages
# (digital_twin, controllers) are importable regardless of working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import yaml
from stable_baselines3 import PPO

from controllers.pid_baseline import PIDController
from digital_twin.cooling_env import CoolingEnv

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("dashboard")

# Path resolution (no hardcoded absolute paths)
PROJECT_ROOT = _PROJECT_ROOT
CONFIG_PATH = PROJECT_ROOT / "configs" / "system_config.yaml"
MODEL_PATH = PROJECT_ROOT / "rl" / "models" / "final_model.zip"
MODEL_METADATA_PATH = MODEL_PATH.with_name(f"{MODEL_PATH.stem}_metadata.json")

PERSISTENT_CAPTION = (
    "Simulated digital-twin model. Physical parameters are assumed, not measured. "
    "Agent trained at load level 3; other levels test generalisation."
)

# Grid emission factor constants (static assumed values matching CoolingEnv)
GRID_FACTORS: Dict[str, float] = {
    "coal": 1.10,
    "india": 0.82,
    "solar": 0.04,
}


def _load_system_config() -> Tuple[Dict[str, Any], bool]:
    """Loads system_config.yaml; returns (config_dict, loaded_ok)."""
    if not CONFIG_PATH.exists():
        return {}, False
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            return {}, False
        return data, True
    except Exception:
        logger.exception("Failed to load config from %s", CONFIG_PATH)
        return {}, False


def _load_model_metadata() -> Dict[str, Any]:
    """Loads model metadata JSON next to MODEL_PATH; returns empty dict if absent."""
    if not MODEL_METADATA_PATH.exists():
        return {}
    try:
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        logger.exception("Failed to load model metadata from %s", MODEL_METADATA_PATH)
        return {}


def _get_rl_weights() -> Tuple[Any, Any, Any]:
    """Returns (alpha, beta, gamma) from model metadata JSON, or 'unknown' if absent."""
    meta = _load_model_metadata()
    weights = meta.get("reward_weights", {}) if isinstance(meta.get("reward_weights"), dict) else {}
    return (
        weights.get("alpha", "unknown"),
        weights.get("beta", "unknown"),
        weights.get("gamma", "unknown"),
    )


def _get_idle_w() -> float:
    """Returns idle_w threshold from system_config.yaml workload section."""
    cfg, _ = _load_system_config()
    return float(cfg.get("workload", {}).get("idle_w", 150))


# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Carbon-Aware Cooling Twin | RL vs Baseline",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Theme & Global CSS Injection (Strictly monochrome, serif titles, mono numbers)
# -----------------------------------------------------------------------------
def inject_monochrome_theme() -> None:
    """Injects high-fidelity dark monochrome styling matching reference."""
    css = """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        /* Base backgrounds and resets */
        html, body, [class*="css"], .stApp {
            background-color: #0b0b0b !important;
            color: #f5f5f5 !important;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }

        /* Typography */
        h1, h2, h3, h4, .serif-heading {
            font-family: Georgia, 'Times New Roman', Times, serif !important;
            color: #f5f5f5 !important;
            font-weight: 400 !important;
            letter-spacing: -0.01em;
        }

        .mono-text, code, pre, [data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', 'SF Mono', Consolas, monospace !important;
        }

        /* Keep the header and sidebar toggle always reachable; hide menu/footer/toolbar actions. */
        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        #MainMenu, footer, [data-testid="stToolbarActions"], .stAppDeployButton, [data-testid="stStatusWidget"] {
            display: none !important;
        }
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapsedControl"],
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {
            visibility: visible !important;
            opacity: 1 !important;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #0e0e0e !important;
            border-right: 1px solid #2a2a2a !important;
            padding-top: 1.5rem !important;
        }
        section[data-testid="stSidebar"] * {
            color: #f5f5f5 !important;
        }

        /* Form Controls */
        div[data-baseweb="select"] > div {
            background-color: #141414 !important;
            border-color: #2a2a2a !important;
            color: #f5f5f5 !important;
        }
        div[data-baseweb="select"] svg {
            fill: #9a9a9a !important;
        }

        /* Streamlit Buttons */
        .stButton > button {
            background-color: #141414 !important;
            color: #f5f5f5 !important;
            border: 1px solid #2a2a2a !important;
            border-radius: 4px !important;
            font-family: -apple-system, BlinkMacSystemFont, sans-serif !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            padding: 8px 16px !important;
            transition: all 0.15s ease !important;
            width: 100% !important;
        }
        .stButton > button:hover {
            border-color: #f5f5f5 !important;
            background-color: #1a1a1a !important;
            color: #ffffff !important;
        }
        .stButton > button:active {
            background-color: #242424 !important;
        }

        /* Coral button accent for RL */
        .rl-button > button {
            border-left: 3px solid #d97757 !important;
        }

        /* Panels */
        .mono-panel {
            background: #141414;
            border: 1px solid #2a2a2a;
            border-radius: 6px;
            padding: 16px 20px;
        }

        /* Custom Scrollbar */
        ::-webkit-scrollbar {
            width: 6px;
            height: 6px;
        }
        ::-webkit-scrollbar-track {
            background: #0b0b0b;
        }
        ::-webkit-scrollbar-thumb {
            background: #2a2a2a;
            border-radius: 3px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: #444444;
        }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Model & Simulation Loading (Cached & Pure Physics)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_ppo_policy(model_path: str) -> PPO:
    """
    Loads trained PPO agent from disk using CPU, with cross-version fallback.

    Args:
        model_path: Path to the .zip model weights.
    Returns:
        Loaded Stable-Baselines3 PPO model.
    """
    logger.info("Loading PPO policy from %s...", model_path)
    try:
        return PPO.load(model_path, device="cpu")
    except Exception as exc:
        logger.warning(
            "Standard PPO.load failed (%s); retrying with custom_objects for cross-version inference.",
            exc,
        )
        return PPO.load(
            model_path,
            device="cpu",
            custom_objects={
                "lr_schedule": lambda _: 0.0,
                "clip_range": lambda _: 0.1,
            },
        )


@st.cache_data
def simulate_scenario(
    grid_name: str,
    load_level: int,
    baseline_type: str,
    total_steps: int = 1000
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Simulates baseline and PPO controllers on identical thermal scenario and grid.
    Pattern is fixed at seed=0.

    Args:
        grid_name: Grid type ('coal', 'india', or 'solar').
        load_level: Heat load level 1-5 (sets active_w and duty).
        baseline_type: 'Fixed-Full' or 'PID'.
        total_steps: Number of simulation steps (1000).

    Returns:
        Tuple of (baseline_records, ppo_records).
    """
    pattern = 0  # fixed pattern
    logger.info(
        "Running simulation: Grid=%s | Level=%d | Baseline=%s | Steps=%d",
        grid_name, load_level, baseline_type, total_steps
    )

    reset_options = {"workload": "cyclic", "initial_temp": 75.0, "load_level": load_level}

    # 1. Baseline Simulation
    env_baseline = CoolingEnv(config_path=str(CONFIG_PATH) if CONFIG_PATH.exists() else "configs/system_config.yaml")
    env_baseline.set_grid(grid_name)
    obs_b, _ = env_baseline.reset(seed=pattern, options=reset_options)

    pid_ctrl = PIDController(Kp=5.0, Ki=0.1, Kd=2.0, setpoint=60.0) if baseline_type == "PID" else None

    baseline_records: List[Dict[str, Any]] = []
    for step_idx in range(total_steps):
        if baseline_type == "PID" and pid_ctrl is not None:
            raw_out = pid_ctrl.compute(float(obs_b[0]), dt=1.0)
            action_b = np.array([
                np.clip(raw_out / 100.0, 0.0, 1.0),
                np.clip(raw_out / 150.0, 0.0, 1.0)
            ], dtype=np.float32)
        else:
            action_b = np.array([1.0, 1.0], dtype=np.float32)

        obs_b, reward_b, term_b, trunc_b, info_b = env_baseline.step(action_b)
        baseline_records.append({
            "step": step_idx,
            "temp": round(float(info_b["current_temp"]), 2),
            "pump": round(float(info_b["pump_speed"]), 4),
            "fan": round(float(info_b["fan_speed"]), 4),
            "heat_load_w": round(float(info_b["heat_load_w"]), 1),
            "power_kw": round(float(info_b["total_power_kw"]), 4),
            "pump_power_kw": round(float(info_b["pump_power_kw"]), 4),
            "fan_power_kw": round(float(info_b["fan_power_kw"]), 4),
            "co2_kg": round(float(info_b["co2_kg"]), 6),
            "cum_energy_wh": round(float(info_b["total_energy_kwh"] * 1000.0), 2),
            "cum_co2_g": round(float(info_b["total_co2_kg"] * 1000.0), 3),
            "step_energy_kwh": round(float(info_b["energy_kwh"]), 6),
        })

    # 2. PPO Simulation (Identical initial environment conditions)
    env_ppo = CoolingEnv(config_path=str(CONFIG_PATH) if CONFIG_PATH.exists() else "configs/system_config.yaml")
    env_ppo.set_grid(grid_name)
    obs_p, _ = env_ppo.reset(seed=pattern, options=reset_options)

    model = load_ppo_policy(str(MODEL_PATH))
    ppo_records: List[Dict[str, Any]] = []
    for step_idx in range(total_steps):
        action_p, _ = model.predict(obs_p, deterministic=True)
        obs_p, reward_p, term_p, trunc_p, info_p = env_ppo.step(action_p)
        ppo_records.append({
            "step": step_idx,
            "temp": round(float(info_p["current_temp"]), 2),
            "pump": round(float(info_p["pump_speed"]), 4),
            "fan": round(float(info_p["fan_speed"]), 4),
            "heat_load_w": round(float(info_p["heat_load_w"]), 1),
            "power_kw": round(float(info_p["total_power_kw"]), 4),
            "pump_power_kw": round(float(info_p["pump_power_kw"]), 4),
            "fan_power_kw": round(float(info_p["fan_power_kw"]), 4),
            "co2_kg": round(float(info_p["co2_kg"]), 6),
            "cum_energy_wh": round(float(info_p["total_energy_kwh"] * 1000.0), 2),
            "cum_co2_g": round(float(info_p["total_co2_kg"] * 1000.0), 3),
            "step_energy_kwh": round(float(info_p["energy_kwh"]), 6),
        })

    return baseline_records, ppo_records


# -----------------------------------------------------------------------------
# Section 1: Client-Side Simulation HTML/CSS/JS Component
# -----------------------------------------------------------------------------
def build_simulation_html(
    baseline_records: List[Dict[str, Any]],
    ppo_records: List[Dict[str, Any]],
    baseline_label: str,
    idle_w: float,
) -> str:
    """
    Constructs self-contained client-side simulation player.
    - Idle state on load and on sidebar change: zeros, stopped actuators.
    - Single "Start Simulation" + "Reset" button pair (both panels in sync).
    - Smooth rotation via rAF angle accumulation (no CSS animation durations).
    - COOLING POWER (pump+fan) kW as headline; total power shown smaller.
    - Active threshold: heat_load_w > idle_w (from config).
    """
    traj_b_json = json.dumps(baseline_records)
    traj_p_json = json.dumps(ppo_records)

    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
    <meta charset="utf-8">
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            -webkit-user-select: none;
            user-select: none;
        }}
        body {{
            background: #0b0b0b;
            color: #f5f5f5;
            padding: 0;
            margin: 0;
            overflow-x: hidden;
        }}
        .sim-container {{
            display: flex;
            flex-direction: column;
            gap: 12px;
            width: 100%;
        }}
        .panels-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 14px;
            width: 100%;
        }}
        @media (max-width: 820px) {{
            .panels-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        .panel {{
            background: #141414;
            border: 1px solid #2a2a2a;
            border-radius: 6px;
            padding: 16px;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }}
        .panel-header {{
            display: flex;
            flex-direction: column;
            padding-bottom: 4px;
        }}
        .panel-title {{
            font-family: Georgia, 'Times New Roman', serif;
            font-size: 18px;
            font-weight: 500;
            color: #f5f5f5;
            letter-spacing: -0.01em;
        }}
        .coral-line {{
            height: 2px;
            background: #d97757;
            width: 100%;
            margin-top: 6px;
            border-radius: 1px;
        }}
        .grey-line {{
            height: 2px;
            background: #2a2a2a;
            width: 100%;
            margin-top: 6px;
            border-radius: 1px;
        }}

        /* Visual Actuators Box */
        .actuators-row {{
            display: grid;
            grid-template-columns: 1fr 1.2fr 1fr;
            gap: 10px;
            background: #0f0f0f;
            border: 1px solid #222222;
            border-radius: 5px;
            padding: 12px;
            align-items: center;
        }}
        .actuator-box {{
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            gap: 6px;
        }}
        .actuator-title {{
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #9a9a9a;
            font-weight: 600;
        }}
        .actuator-status {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #f5f5f5;
        }}

        /* Fan SVG */
        .fan-svg {{
            width: 72px;
            height: 72px;
        }}

        /* Pump SVG */
        .pump-svg {{
            width: 95px;
            height: 72px;
        }}

        /* Heater Block */
        .heater-block {{
            width: 100%;
            height: 70px;
            border-radius: 4px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            transition: background-color 0.1s ease, box-shadow 0.1s ease, border-color 0.1s ease;
            background-color: #333333;
            border: 1px solid #2a2a2a;
        }}
        .heater-core-label {{
            font-size: 9px;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            font-weight: 700;
        }}
        .heater-temp-val {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 15px;
            font-weight: 700;
            margin-top: 2px;
        }}

        /* Heat Load Live Strip */
        .heat-strip-container {{
            display: flex;
            flex-direction: column;
            gap: 4px;
            background: #101010;
            border: 1px solid #222222;
            border-radius: 4px;
            padding: 8px 10px;
        }}
        .heat-strip-meta {{
            display: flex;
            justify-content: space-between;
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #9a9a9a;
        }}
        .heat-strip-track {{
            width: 100%;
            height: 6px;
            background: #1c1c1c;
            border-radius: 3px;
            overflow: hidden;
        }}
        .heat-strip-fill {{
            height: 100%;
            width: 10%;
            background: #555555;
            transition: width 0.15s ease, background-color 0.15s ease;
        }}

        /* Big Monospace Readouts */
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 8px;
        }}
        .metric-cell {{
            background: #101010;
            border: 1px solid #222222;
            border-radius: 4px;
            padding: 8px 10px;
        }}
        .metric-label {{
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #9a9a9a;
            font-weight: 500;
        }}
        .metric-number {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 15px;
            font-weight: 700;
            color: #f5f5f5;
            margin-top: 3px;
        }}
        /* Headline cooling power — larger */
        .metric-number-headline {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 19px;
            font-weight: 700;
            color: #d97757;
            margin-top: 3px;
        }}
        .metric-number-secondary {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 500;
            color: #777777;
            margin-top: 1px;
        }}

        /* Controls Bar */
        .controls-bar {{
            background: #141414;
            border: 1px solid #2a2a2a;
            border-radius: 6px;
            padding: 12px 16px;
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            align-items: center;
            justify-content: space-between;
        }}
        .controls-buttons {{
            display: flex;
            gap: 8px;
            align-items: center;
        }}
        .c-btn {{
            background: #1c1c1c;
            border: 1px solid #2a2a2a;
            color: #f5f5f5;
            padding: 7px 14px;
            border-radius: 4px;
            font-size: 12px;
            cursor: pointer;
            transition: all 0.15s ease;
        }}
        .c-btn:hover {{
            background: #282828;
            border-color: #666;
        }}
        .c-btn.active {{
            background: #333333;
            border-color: #f5f5f5;
        }}
        .scrubber-group {{
            display: flex;
            align-items: center;
            gap: 12px;
            flex: 1;
            min-width: 260px;
        }}
        .scrubber-slider {{
            flex: 1;
            accent-color: #f5f5f5;
            cursor: pointer;
            height: 5px;
            background: #2a2a2a;
            border-radius: 3px;
        }}
        .step-badge {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: #9a9a9a;
            min-width: 140px;
            text-align: right;
        }}
        .step-badge span {{
            color: #f5f5f5;
            font-weight: 600;
        }}
    </style>
    </head>
    <body>
    <div class="sim-container">
        <!-- Dual Panels -->
        <div class="panels-grid">
            <!-- Left Panel: Baseline (Before) -->
            <div class="panel">
                <div class="panel-header">
                    <div class="panel-title">{baseline_label}</div>
                    <div class="grey-line"></div>
                </div>

                <div class="actuators-row">
                    <!-- Fan -->
                    <div class="actuator-box">
                        <div class="actuator-title">Fan Unit</div>
                        <svg viewBox="0 0 72 72" class="fan-svg" id="b-fan-svg">
                            <circle cx="36" cy="36" r="32" fill="#181818" stroke="#2c2c2c" stroke-width="2"/>
                            <g id="b-fan-blades">
                                <circle cx="36" cy="36" r="8" fill="#333333"/>
                                <path d="M36 28 C30 16, 20 10, 36 4 C42 12, 40 20, 36 28 Z" fill="#888888"/>
                                <path d="M44 36 C56 30, 62 20, 68 36 C60 42, 52 40, 44 36 Z" fill="#888888"/>
                                <path d="M36 44 C42 56, 52 62, 36 68 C30 60, 32 52, 36 44 Z" fill="#888888"/>
                                <path d="M28 36 C16 42, 10 52, 4 36 C12 30, 20 32, 28 36 Z" fill="#888888"/>
                                <circle cx="36" cy="36" r="3" fill="#e0e0e0"/>
                            </g>
                        </svg>
                        <div class="actuator-status" id="b-fan-status">0.0%</div>
                    </div>

                    <!-- Pump -->
                    <div class="actuator-box">
                        <div class="actuator-title">Coolant Pump</div>
                        <svg viewBox="0 0 95 72" class="pump-svg">
                            <path d="M5 36 L25 36" stroke="#2c2c2c" stroke-width="8" fill="none"/>
                            <path d="M5 36 L25 36" id="b-pipe-flow-1" stroke="#aaaaaa" stroke-width="2" stroke-dasharray="5 5" fill="none"/>
                            <circle cx="45" cy="36" r="20" fill="#181818" stroke="#333333" stroke-width="2"/>
                            <rect x="40" y="8" width="10" height="12" fill="#181818" stroke="#333333" stroke-width="1.5"/>
                            <path d="M45 14 L90 14" stroke="#2c2c2c" stroke-width="7" fill="none"/>
                            <path d="M45 14 L90 14" id="b-pipe-flow-2" stroke="#aaaaaa" stroke-width="2" stroke-dasharray="5 5" fill="none"/>
                            <g id="b-pump-impeller">
                                <circle cx="45" cy="36" r="5" fill="#f5f5f5"/>
                                <path d="M45 31 Q52 24 45 20" stroke="#999" stroke-width="2" fill="none"/>
                                <path d="M50 36 Q57 43 61 36" stroke="#999" stroke-width="2" fill="none"/>
                                <path d="M45 41 Q38 48 45 52" stroke="#999" stroke-width="2" fill="none"/>
                                <path d="M40 36 Q33 29 29 36" stroke="#999" stroke-width="2" fill="none"/>
                            </g>
                        </svg>
                        <div class="actuator-status" id="b-pump-status">0.0%</div>
                    </div>

                    <!-- Heater Block -->
                    <div class="actuator-box">
                        <div class="actuator-title">Core Heat</div>
                        <div class="heater-block" id="b-heater-block">
                            <div class="heater-core-label">HEATER</div>
                            <div class="heater-temp-val" id="b-heater-temp">—</div>
                        </div>
                        <div class="actuator-status" id="b-heater-status">Standby</div>
                    </div>
                </div>

                <!-- Heat Load Live Strip -->
                <div class="heat-strip-container">
                    <div class="heat-strip-meta">
                        <span>Heat Load Demand</span>
                        <span id="b-heatload-text">— W</span>
                    </div>
                    <div class="heat-strip-track">
                        <div class="heat-strip-fill" id="b-heatload-fill"></div>
                    </div>
                </div>

                <!-- Big Monospace Readouts -->
                <div class="metrics-grid">
                    <div class="metric-cell">
                        <div class="metric-label">COOLING POWER</div>
                        <div class="metric-number-headline" id="b-readout-cooling">0.000 kW</div>
                        <div class="metric-number-secondary" id="b-readout-power">total: 0.000 kW</div>
                    </div>
                    <div class="metric-cell">
                        <div class="metric-label">FAN SPEED</div>
                        <div class="metric-number" id="b-readout-fan">0.0%</div>
                    </div>
                    <div class="metric-cell">
                        <div class="metric-label">PUMP SPEED</div>
                        <div class="metric-number" id="b-readout-pump">0.0%</div>
                    </div>
                    <div class="metric-cell">
                        <div class="metric-label">TEMPERATURE</div>
                        <div class="metric-number" id="b-readout-temp">—</div>
                    </div>
                    <div class="metric-cell">
                        <div class="metric-label">CO₂ SO FAR</div>
                        <div class="metric-number" id="b-readout-co2">0.0 g</div>
                    </div>
                    <div class="metric-cell">
                        <div class="metric-label">ENERGY SO FAR</div>
                        <div class="metric-number" id="b-readout-energy">0.0 Wh</div>
                    </div>
                </div>
            </div>

            <!-- Right Panel: RL Agent (After) -->
            <div class="panel">
                <div class="panel-header">
                    <div class="panel-title">After: RL Agent</div>
                    <div class="coral-line"></div>
                </div>

                <div class="actuators-row">
                    <!-- Fan -->
                    <div class="actuator-box">
                        <div class="actuator-title">Fan Unit</div>
                        <svg viewBox="0 0 72 72" class="fan-svg" id="p-fan-svg">
                            <circle cx="36" cy="36" r="32" fill="#181818" stroke="#2c2c2c" stroke-width="2"/>
                            <g id="p-fan-blades">
                                <circle cx="36" cy="36" r="8" fill="#333333"/>
                                <path d="M36 28 C30 16, 20 10, 36 4 C42 12, 40 20, 36 28 Z" fill="#888888"/>
                                <path d="M44 36 C56 30, 62 20, 68 36 C60 42, 52 40, 44 36 Z" fill="#888888"/>
                                <path d="M36 44 C42 56, 52 62, 36 68 C30 60, 32 52, 36 44 Z" fill="#888888"/>
                                <path d="M28 36 C16 42, 10 52, 4 36 C12 30, 20 32, 28 36 Z" fill="#888888"/>
                                <circle cx="36" cy="36" r="3" fill="#e0e0e0"/>
                            </g>
                        </svg>
                        <div class="actuator-status" id="p-fan-status">0.0%</div>
                    </div>

                    <!-- Pump -->
                    <div class="actuator-box">
                        <div class="actuator-title">Coolant Pump</div>
                        <svg viewBox="0 0 95 72" class="pump-svg">
                            <path d="M5 36 L25 36" stroke="#2c2c2c" stroke-width="8" fill="none"/>
                            <path d="M5 36 L25 36" id="p-pipe-flow-1" stroke="#aaaaaa" stroke-width="2" stroke-dasharray="5 5" fill="none"/>
                            <circle cx="45" cy="36" r="20" fill="#181818" stroke="#333333" stroke-width="2"/>
                            <rect x="40" y="8" width="10" height="12" fill="#181818" stroke="#333333" stroke-width="1.5"/>
                            <path d="M45 14 L90 14" stroke="#2c2c2c" stroke-width="7" fill="none"/>
                            <path d="M45 14 L90 14" id="p-pipe-flow-2" stroke="#aaaaaa" stroke-width="2" stroke-dasharray="5 5" fill="none"/>
                            <g id="p-pump-impeller">
                                <circle cx="45" cy="36" r="5" fill="#f5f5f5"/>
                                <path d="M45 31 Q52 24 45 20" stroke="#999" stroke-width="2" fill="none"/>
                                <path d="M50 36 Q57 43 61 36" stroke="#999" stroke-width="2" fill="none"/>
                                <path d="M45 41 Q38 48 45 52" stroke="#999" stroke-width="2" fill="none"/>
                                <path d="M40 36 Q33 29 29 36" stroke="#999" stroke-width="2" fill="none"/>
                            </g>
                        </svg>
                        <div class="actuator-status" id="p-pump-status">0.0%</div>
                    </div>

                    <!-- Heater Block -->
                    <div class="actuator-box">
                        <div class="actuator-title">Core Heat</div>
                        <div class="heater-block" id="p-heater-block">
                            <div class="heater-core-label">HEATER</div>
                            <div class="heater-temp-val" id="p-heater-temp">—</div>
                        </div>
                        <div class="actuator-status" id="p-heater-status">Standby</div>
                    </div>
                </div>

                <!-- Heat Load Live Strip -->
                <div class="heat-strip-container">
                    <div class="heat-strip-meta">
                        <span>Heat Load Demand</span>
                        <span id="p-heatload-text">— W</span>
                    </div>
                    <div class="heat-strip-track">
                        <div class="heat-strip-fill" id="p-heatload-fill"></div>
                    </div>
                </div>

                <!-- Big Monospace Readouts -->
                <div class="metrics-grid">
                    <div class="metric-cell">
                        <div class="metric-label">COOLING POWER</div>
                        <div class="metric-number-headline" id="p-readout-cooling">0.000 kW</div>
                        <div class="metric-number-secondary" id="p-readout-power">total: 0.000 kW</div>
                    </div>
                    <div class="metric-cell">
                        <div class="metric-label">FAN SPEED</div>
                        <div class="metric-number" id="p-readout-fan">0.0%</div>
                    </div>
                    <div class="metric-cell">
                        <div class="metric-label">PUMP SPEED</div>
                        <div class="metric-number" id="p-readout-pump">0.0%</div>
                    </div>
                    <div class="metric-cell">
                        <div class="metric-label">TEMPERATURE</div>
                        <div class="metric-number" id="p-readout-temp">—</div>
                    </div>
                    <div class="metric-cell">
                        <div class="metric-label">CO₂ SO FAR</div>
                        <div class="metric-number" id="p-readout-co2">0.0 g</div>
                    </div>
                    <div class="metric-cell">
                        <div class="metric-label">ENERGY SO FAR</div>
                        <div class="metric-number" id="p-readout-energy">0.0 Wh</div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Integrated Scrubber & Player Controls -->
        <div class="controls-bar">
            <div class="controls-buttons">
                <button class="c-btn" id="btn-start">▶ Start Simulation</button>
                <button class="c-btn" id="btn-reset">⟲ Reset</button>
            </div>

            <div class="scrubber-group">
                <input type="range" class="scrubber-slider" id="sim-scrubber" min="0" max="999" value="0">
                <div class="step-badge">
                    Step <span id="lbl-step-num">—</span> / 999
                </div>
            </div>
        </div>
    </div>

    <!-- Precomputed Simulation Telemetry JSON -->
    <script id="data-traj-b" type="application/json">{traj_b_json}</script>
    <script id="data-traj-p" type="application/json">{traj_p_json}</script>

    <script>
    (function() {{
        const trajB = JSON.parse(document.getElementById('data-traj-b').textContent);
        const trajP = JSON.parse(document.getElementById('data-traj-p').textContent);
        const totalSteps = trajB.length;
        const IDLE_W = {idle_w};

        // Playback state
        let curStep = 0;
        let isPlaying = false;
        let rafId = null;
        let lastTs = null;
        // Steps per second (fixed speed ≈ 5× real-time, 30fps ≈ 5 steps/frame at 30fps)
        const STEPS_PER_SEC = 150;

        // Rotation angles (degrees) — accumulated per rAF frame
        let bFanAngle = 0, bPumpAngle = 0;
        let pFanAngle = 0, pPumpAngle = 0;
        // Current speeds for rAF (0-1)
        let bFanSpd = 0, bPumpSpd = 0, pFanSpd = 0, pPumpSpd = 0;
        // Pipe dash offsets
        let bPipeOffset = 0, pPipeOffset = 0;

        // Elements
        const scrubber = document.getElementById('sim-scrubber');
        const lblStepNum = document.getElementById('lbl-step-num');
        const btnStart = document.getElementById('btn-start');
        const btnReset = document.getElementById('btn-reset');

        // Left (Baseline)
        const bFanBlades = document.getElementById('b-fan-blades');
        const bFanStatus = document.getElementById('b-fan-status');
        const bPumpImpeller = document.getElementById('b-pump-impeller');
        const bPipeFlow1 = document.getElementById('b-pipe-flow-1');
        const bPipeFlow2 = document.getElementById('b-pipe-flow-2');
        const bPumpStatus = document.getElementById('b-pump-status');
        const bHeaterBlock = document.getElementById('b-heater-block');
        const bHeaterTemp = document.getElementById('b-heater-temp');
        const bHeaterStatus = document.getElementById('b-heater-status');
        const bHeatText = document.getElementById('b-heatload-text');
        const bHeatFill = document.getElementById('b-heatload-fill');
        const bReadFan = document.getElementById('b-readout-fan');
        const bReadPump = document.getElementById('b-readout-pump');
        const bReadTemp = document.getElementById('b-readout-temp');
        const bReadCooling = document.getElementById('b-readout-cooling');
        const bReadPower = document.getElementById('b-readout-power');
        const bReadCO2 = document.getElementById('b-readout-co2');
        const bReadEnergy = document.getElementById('b-readout-energy');

        // Right (RL)
        const pFanBlades = document.getElementById('p-fan-blades');
        const pFanStatus = document.getElementById('p-fan-status');
        const pPumpImpeller = document.getElementById('p-pump-impeller');
        const pPipeFlow1 = document.getElementById('p-pipe-flow-1');
        const pPipeFlow2 = document.getElementById('p-pipe-flow-2');
        const pPumpStatus = document.getElementById('p-pump-status');
        const pHeaterBlock = document.getElementById('p-heater-block');
        const pHeaterTemp = document.getElementById('p-heater-temp');
        const pHeaterStatus = document.getElementById('p-heater-status');
        const pHeatText = document.getElementById('p-heatload-text');
        const pHeatFill = document.getElementById('p-heatload-fill');
        const pReadFan = document.getElementById('p-readout-fan');
        const pReadPump = document.getElementById('p-readout-pump');
        const pReadTemp = document.getElementById('p-readout-temp');
        const pReadCooling = document.getElementById('p-readout-cooling');
        const pReadPower = document.getElementById('p-readout-power');
        const pReadCO2 = document.getElementById('p-readout-co2');
        const pReadEnergy = document.getElementById('p-readout-energy');

        function applyIdleState() {{
            // Left
            bFanAngle = 0; bPumpAngle = 0; bFanSpd = 0; bPumpSpd = 0; bPipeOffset = 0;
            bFanBlades.setAttribute('transform', 'rotate(0 36 36)');
            bPumpImpeller.setAttribute('transform', 'rotate(0 45 36)');
            bPipeFlow1.style.strokeDashoffset = '0';
            bPipeFlow2.style.strokeDashoffset = '0';
            bFanStatus.textContent = '0.0%';
            bPumpStatus.textContent = '0.0%';
            bHeaterTemp.textContent = '—';
            bHeaterBlock.style.backgroundColor = '#333333';
            bHeaterBlock.style.color = '#f5f5f5';
            bHeaterBlock.style.border = '1px solid #2a2a2a';
            bHeaterBlock.style.boxShadow = 'none';
            bHeaterStatus.textContent = 'Standby';
            bHeaterStatus.style.color = '#9a9a9a';
            bHeatText.textContent = '— W';
            bHeatFill.style.width = '10%';
            bHeatFill.style.backgroundColor = '#555555';
            bReadFan.textContent = '0.0%';
            bReadPump.textContent = '0.0%';
            bReadTemp.textContent = '—';
            bReadCooling.textContent = '0.000 kW';
            bReadPower.textContent = 'total: 0.000 kW';
            bReadCO2.textContent = '0.0 g';
            bReadEnergy.textContent = '0.0 Wh';
            // Right
            pFanAngle = 0; pPumpAngle = 0; pFanSpd = 0; pPumpSpd = 0; pPipeOffset = 0;
            pFanBlades.setAttribute('transform', 'rotate(0 36 36)');
            pPumpImpeller.setAttribute('transform', 'rotate(0 45 36)');
            pPipeFlow1.style.strokeDashoffset = '0';
            pPipeFlow2.style.strokeDashoffset = '0';
            pFanStatus.textContent = '0.0%';
            pPumpStatus.textContent = '0.0%';
            pHeaterTemp.textContent = '—';
            pHeaterBlock.style.backgroundColor = '#333333';
            pHeaterBlock.style.color = '#f5f5f5';
            pHeaterBlock.style.border = '1px solid #2a2a2a';
            pHeaterBlock.style.boxShadow = 'none';
            pHeaterStatus.textContent = 'Standby';
            pHeaterStatus.style.color = '#9a9a9a';
            pHeatText.textContent = '— W';
            pHeatFill.style.width = '10%';
            pHeatFill.style.backgroundColor = '#555555';
            pReadFan.textContent = '0.0%';
            pReadPump.textContent = '0.0%';
            pReadTemp.textContent = '—';
            pReadCooling.textContent = '0.000 kW';
            pReadPower.textContent = 'total: 0.000 kW';
            pReadCO2.textContent = '0.0 g';
            pReadEnergy.textContent = '0.0 Wh';
            scrubber.value = 0;
            lblStepNum.textContent = '—';
        }}

        function updateSideData(record, fanStatus, pumpStatus, heater, heaterTemp, heaterStatus,
                                heatText, heatFill, rFan, rPump, rTemp, rCooling, rPower, rCO2, rEnergy) {{
            const fanSpd = record.fan;
            const pumpSpd = record.pump;
            const temp = record.temp;
            const heatW = record.heat_load_w;
            const coolingKw = (record.pump_power_kw || 0) + (record.fan_power_kw || 0);
            const totalKw = record.power_kw || 0;

            fanStatus.textContent = (fanSpd * 100).toFixed(1) + '%';
            pumpStatus.textContent = (pumpSpd * 100).toFixed(1) + '%';
            rFan.textContent = (fanSpd * 100).toFixed(1) + '%';
            rPump.textContent = (pumpSpd * 100).toFixed(1) + '%';

            // Heater brightness and glow
            const norm = Math.max(0, Math.min(1, (temp - 25.0) / 60.0));
            const lightness = Math.round(18 + norm * 62);
            heater.style.backgroundColor = `hsl(0, 0%, ${{lightness}}%)`;
            const textColor = lightness > 48 ? '#0b0b0b' : '#f5f5f5';
            heater.style.color = textColor;
            heaterTemp.textContent = temp.toFixed(1) + '°C';

            if (temp > 65.0) {{
                heater.style.border = '1px solid #f5f5f5';
                heater.style.boxShadow = '0 0 10px rgba(245, 245, 245, 0.65), inset 0 0 4px rgba(245, 245, 245, 0.3)';
                heaterStatus.textContent = 'High Temp (>65°C)';
                heaterStatus.style.color = '#f5f5f5';
            }} else if (temp < 55.0) {{
                heater.style.border = '1px solid #2a2a2a';
                heater.style.boxShadow = 'none';
                heaterStatus.textContent = 'Overcooled (<55°C)';
                heaterStatus.style.color = '#9a9a9a';
            }} else {{
                heater.style.border = '1px solid #2a2a2a';
                heater.style.boxShadow = 'none';
                heaterStatus.textContent = 'Optimal (55-65°C)';
                heaterStatus.style.color = '#9a9a9a';
            }}

            // Heat Load Strip — threshold from config idle_w
            const isActive = heatW > IDLE_W;
            heatText.textContent = `${{Math.round(heatW)}} W (${{isActive ? 'ACTIVE' : 'IDLE'}})`;
            const pct = Math.min(100, Math.max(10, ((heatW - 100) / 550) * 100));
            heatFill.style.width = pct + '%';
            heatFill.style.backgroundColor = isActive ? '#f5f5f5' : '#555555';

            // Readouts
            rTemp.textContent = temp.toFixed(1) + '°C';
            rCooling.textContent = coolingKw.toFixed(3) + ' kW';
            rPower.textContent = 'total: ' + totalKw.toFixed(3) + ' kW';
            rCO2.textContent = record.cum_co2_g.toFixed(1) + ' g';
            rEnergy.textContent = record.cum_energy_wh.toFixed(1) + ' Wh';

            return {{ fanSpd, pumpSpd }};
        }}

        // rAF loop for smooth SVG rotation
        function rafLoop(ts) {{
            if (!isPlaying) {{ rafId = null; return; }}
            const dt = lastTs === null ? 0 : Math.min((ts - lastTs) / 1000, 0.1); // seconds, capped
            lastTs = ts;

            // Advance step counter based on elapsed time
            const stepsToAdvance = STEPS_PER_SEC * dt;
            const newStep = Math.min(totalSteps - 1, Math.floor(curStep + stepsToAdvance));
            if (newStep !== curStep) {{
                curStep = newStep;
                const recB = trajB[curStep];
                const recP = trajP[curStep];

                const bSpeeds = updateSideData(recB, bFanStatus, bPumpStatus, bHeaterBlock, bHeaterTemp, bHeaterStatus,
                    bHeatText, bHeatFill, bReadFan, bReadPump, bReadTemp, bReadCooling, bReadPower, bReadCO2, bReadEnergy);
                const pSpeeds = updateSideData(recP, pFanStatus, pPumpStatus, pHeaterBlock, pHeaterTemp, pHeaterStatus,
                    pHeatText, pHeatFill, pReadFan, pReadPump, pReadTemp, pReadCooling, pReadPower, pReadCO2, pReadEnergy);

                bFanSpd = bSpeeds.fanSpd;
                bPumpSpd = bSpeeds.pumpSpd;
                pFanSpd = pSpeeds.fanSpd;
                pPumpSpd = pSpeeds.pumpSpd;

                scrubber.value = curStep;
                lblStepNum.textContent = curStep;

                if (curStep >= totalSteps - 1) {{
                    isPlaying = false;
                    btnStart.textContent = '▶ Start Simulation';
                    rafId = null;
                    lastTs = null;
                    return;
                }}
            }}

            // Accumulate rotation angles (degrees/sec proportional to speed)
            const FAN_MAX_DEG_S = 720;  // 2 rev/s at full speed
            const PUMP_MAX_DEG_S = 540;
            const PIPE_MAX_PX_S = 40;

            bFanAngle = (bFanAngle + bFanSpd * FAN_MAX_DEG_S * dt) % 360;
            bPumpAngle = (bPumpAngle + bPumpSpd * PUMP_MAX_DEG_S * dt) % 360;
            pFanAngle = (pFanAngle + pFanSpd * FAN_MAX_DEG_S * dt) % 360;
            pPumpAngle = (pPumpAngle + pPumpSpd * PUMP_MAX_DEG_S * dt) % 360;
            bPipeOffset = (bPipeOffset - bPumpSpd * PIPE_MAX_PX_S * dt);
            pPipeOffset = (pPipeOffset - pPumpSpd * PIPE_MAX_PX_S * dt);

            bFanBlades.setAttribute('transform', `rotate(${{bFanAngle.toFixed(2)}} 36 36)`);
            bPumpImpeller.setAttribute('transform', `rotate(${{bPumpAngle.toFixed(2)}} 45 36)`);
            pFanBlades.setAttribute('transform', `rotate(${{pFanAngle.toFixed(2)}} 36 36)`);
            pPumpImpeller.setAttribute('transform', `rotate(${{pPumpAngle.toFixed(2)}} 45 36)`);
            bPipeFlow1.style.strokeDashoffset = bPipeOffset.toFixed(2);
            bPipeFlow2.style.strokeDashoffset = bPipeOffset.toFixed(2);
            pPipeFlow1.style.strokeDashoffset = pPipeOffset.toFixed(2);
            pPipeFlow2.style.strokeDashoffset = pPipeOffset.toFixed(2);

            rafId = requestAnimationFrame(rafLoop);
        }}

        function startPlaying() {{
            if (curStep >= totalSteps - 1) {{ curStep = 0; }}
            isPlaying = true;
            lastTs = null;
            btnStart.textContent = '⏸ Pause';
            if (!rafId) {{ rafId = requestAnimationFrame(rafLoop); }}
        }}

        function pausePlaying() {{
            isPlaying = false;
            btnStart.textContent = '▶ Start Simulation';
            if (rafId) {{ cancelAnimationFrame(rafId); rafId = null; }}
            lastTs = null;
        }}

        // Button listeners
        btnStart.addEventListener('click', () => {{
            if (isPlaying) {{ pausePlaying(); }} else {{ startPlaying(); }}
        }});

        btnReset.addEventListener('click', () => {{
            pausePlaying();
            curStep = 0;
            applyIdleState();
        }});

        scrubber.addEventListener('input', (e) => {{
            const val = parseInt(e.target.value, 10);
            curStep = val;
            const recB = trajB[val];
            const recP = trajP[val];
            const bSpeeds = updateSideData(recB, bFanStatus, bPumpStatus, bHeaterBlock, bHeaterTemp, bHeaterStatus,
                bHeatText, bHeatFill, bReadFan, bReadPump, bReadTemp, bReadCooling, bReadPower, bReadCO2, bReadEnergy);
            const pSpeeds = updateSideData(recP, pFanStatus, pPumpStatus, pHeaterBlock, pHeaterTemp, pHeaterStatus,
                pHeatText, pHeatFill, pReadFan, pReadPump, pReadTemp, pReadCooling, pReadPower, pReadCO2, pReadEnergy);
            bFanSpd = bSpeeds.fanSpd; bPumpSpd = bSpeeds.pumpSpd;
            pFanSpd = pSpeeds.fanSpd; pPumpSpd = pSpeeds.pumpSpd;
            lblStepNum.textContent = val;
        }});

        // Initial state: idle (zeros, stopped)
        applyIdleState();

        // Dynamically fit iframe height when same-origin (min 620 px)
        function syncIframeHeight() {{
            try {{
                if (window.frameElement) {{
                    const container = document.querySelector('.sim-container');
                    const desired = Math.max(620, (container ? container.scrollHeight : document.body.scrollHeight) + 20);
                    window.frameElement.style.height = desired + 'px';
                }}
            }} catch (_err) {{
                // Cross-origin iframe fallback relies on scrolling=True.
            }}
        }}
        window.addEventListener('load', syncIframeHeight);
        window.addEventListener('resize', syncIframeHeight);
        setTimeout(syncIframeHeight, 80);
    }})();
    </script>
    </body>
    </html>
    """


# -----------------------------------------------------------------------------
# Section 2 & 3: Plotly Figures & Metrics
# -----------------------------------------------------------------------------
def build_speed_charts(
    baseline_records: List[Dict[str, Any]],
    ppo_records: List[Dict[str, Any]],
    idle_w: float
) -> Tuple[go.Figure, go.Figure]:
    """
    Constructs Plotly charts for pump and fan speed over time.
    Transparent background, coral for RL, dashed grey for baseline,
    and faint grey area behind for active heat load.
    """
    steps = [r["step"] for r in baseline_records]
    b_pump = [r["pump"] * 100.0 for r in baseline_records]
    p_pump = [r["pump"] * 100.0 for r in ppo_records]
    b_fan = [r["fan"] * 100.0 for r in baseline_records]
    p_fan = [r["fan"] * 100.0 for r in ppo_records]

    # Heat load normalized 0-100 for background shading (using idle_w threshold)
    heat_shade = [100.0 if r["heat_load_w"] > idle_w else 0.0 for r in baseline_records]

    # 1. Pump Speed Figure
    fig_pump = go.Figure()
    fig_pump.add_trace(go.Scatter(
        x=steps, y=heat_shade,
        fill="tozeroy",
        fillcolor="rgba(255, 255, 255, 0.05)",
        line=dict(color="rgba(255, 255, 255, 0.0)", width=0),
        name="Active Heat Load",
        hoverinfo="skip"
    ))
    fig_pump.add_trace(go.Scatter(
        x=steps, y=b_pump,
        mode="lines",
        line=dict(color="#777777", width=1.8, dash="dash"),
        name="Baseline Pump"
    ))
    fig_pump.add_trace(go.Scatter(
        x=steps, y=p_pump,
        mode="lines",
        line=dict(color="#d97757", width=2.4),
        name="RL Pump"
    ))
    fig_pump.update_layout(
        title=dict(text="Pump Speed Over Time (%)", font=dict(family="Georgia, serif", size=14, color="#f5f5f5")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=40, b=30),
        height=260,
        xaxis=dict(showgrid=True, gridcolor="#222222", zeroline=False, tickfont=dict(family="JetBrains Mono", size=10, color="#9a9a9a")),
        yaxis=dict(showgrid=True, gridcolor="#222222", zeroline=False, range=[-2, 105], tickfont=dict(family="JetBrains Mono", size=10, color="#9a9a9a")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="-apple-system", size=10, color="#f5f5f5"))
    )

    # 2. Fan Speed Figure
    fig_fan = go.Figure()
    fig_fan.add_trace(go.Scatter(
        x=steps, y=heat_shade,
        fill="tozeroy",
        fillcolor="rgba(255, 255, 255, 0.05)",
        line=dict(color="rgba(255, 255, 255, 0.0)", width=0),
        name="Active Heat Load",
        hoverinfo="skip"
    ))
    fig_fan.add_trace(go.Scatter(
        x=steps, y=b_fan,
        mode="lines",
        line=dict(color="#777777", width=1.8, dash="dash"),
        name="Baseline Fan"
    ))
    fig_fan.add_trace(go.Scatter(
        x=steps, y=p_fan,
        mode="lines",
        line=dict(color="#d97757", width=2.4),
        name="RL Fan"
    ))
    fig_fan.update_layout(
        title=dict(text="Fan Speed Over Time (%)", font=dict(family="Georgia, serif", size=14, color="#f5f5f5")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=40, b=30),
        height=260,
        xaxis=dict(showgrid=True, gridcolor="#222222", zeroline=False, tickfont=dict(family="JetBrains Mono", size=10, color="#9a9a9a")),
        yaxis=dict(showgrid=True, gridcolor="#222222", zeroline=False, range=[-2, 105], tickfont=dict(family="JetBrains Mono", size=10, color="#9a9a9a")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="-apple-system", size=10, color="#f5f5f5"))
    )

    return fig_pump, fig_fan


def build_temp_comparison_chart(
    baseline_records: List[Dict[str, Any]],
    ppo_records: List[Dict[str, Any]]
) -> go.Figure:
    """
    Constructs temperature trajectory chart with 55-65°C shaded safe band.
    """
    steps = [r["step"] for r in baseline_records]
    b_temp = [r["temp"] for r in baseline_records]
    p_temp = [r["temp"] for r in ppo_records]

    fig = go.Figure()
    # 55-65°C Shaded grey band
    fig.add_hrect(
        y0=55.0, y1=65.0,
        fillcolor="rgba(255, 255, 255, 0.08)",
        line_width=0,
        layer="below",
        annotation_text="Target Band (55°C – 65°C)",
        annotation_position="top left",
        annotation_font=dict(family="-apple-system", size=10, color="#888888")
    )
    fig.add_hline(y=60.0, line_dash="dot", line_color="#555555", line_width=1.2)
    fig.add_hline(y=65.0, line_dash="dash", line_color="#888888", line_width=1.0)

    fig.add_trace(go.Scatter(
        x=steps, y=b_temp,
        mode="lines",
        line=dict(color="#777777", width=1.8, dash="dash"),
        name="Baseline Temp"
    ))
    fig.add_trace(go.Scatter(
        x=steps, y=p_temp,
        mode="lines",
        line=dict(color="#d97757", width=2.5),
        name="RL Agent Temp"
    ))

    fig.update_layout(
        title=dict(text="Core Temperature Trajectory (°C)", font=dict(family="Georgia, serif", size=15, color="#f5f5f5")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=40, b=30),
        height=320,
        xaxis=dict(title="Timestep (Seconds)", showgrid=True, gridcolor="#222222", zeroline=False, tickfont=dict(family="JetBrains Mono", size=10, color="#9a9a9a")),
        yaxis=dict(title="Temperature (°C)", showgrid=True, gridcolor="#222222", zeroline=False, tickfont=dict(family="JetBrains Mono", size=10, color="#9a9a9a")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="-apple-system", size=10, color="#f5f5f5"))
    )
    return fig


def calculate_metrics_table(
    baseline_records: List[Dict[str, Any]],
    ppo_records: List[Dict[str, Any]],
    baseline_label: str
) -> str:
    """
    Computes rigorous metrics exclusively from step records and renders HTML table.
    """
    # 1. Total energy
    b_energy = baseline_records[-1]["cum_energy_wh"]
    p_energy = ppo_records[-1]["cum_energy_wh"]
    d_energy = p_energy - b_energy
    pct_energy = (d_energy / b_energy * 100.0) if b_energy > 0 else 0.0

    # 2. Pump/Fan energy
    b_pf_energy = sum((r["pump_power_kw"] + r["fan_power_kw"]) * (1000.0 / 3600.0) for r in baseline_records)
    p_pf_energy = sum((r["pump_power_kw"] + r["fan_power_kw"]) * (1000.0 / 3600.0) for r in ppo_records)
    d_pf_energy = p_pf_energy - b_pf_energy
    pct_pf_energy = (d_pf_energy / b_pf_energy * 100.0) if b_pf_energy > 0 else 0.0

    # 3. Carbon emissions
    b_co2 = baseline_records[-1]["cum_co2_g"]
    p_co2 = ppo_records[-1]["cum_co2_g"]
    d_co2 = p_co2 - b_co2
    pct_co2 = (d_co2 / b_co2 * 100.0) if b_co2 > 0 else 0.0

    # 4. Thermal statistics
    b_temps = [r["temp"] for r in baseline_records]
    p_temps = [r["temp"] for r in ppo_records]

    b_avg_t = float(np.mean(b_temps))
    p_avg_t = float(np.mean(p_temps))
    d_avg_t = p_avg_t - b_avg_t

    b_std_t = float(np.std(b_temps))
    p_std_t = float(np.std(p_temps))
    d_std_t = p_std_t - b_std_t

    b_in_band = sum(1 for t in b_temps if 55.0 <= t <= 65.0) / len(b_temps) * 100.0
    p_in_band = sum(1 for t in p_temps if 55.0 <= t <= 65.0) / len(p_temps) * 100.0
    d_in_band = p_in_band - b_in_band

    b_overheat = sum(1 for t in b_temps if t > 65.0)
    p_overheat = sum(1 for t in p_temps if t > 65.0)
    d_overheat = p_overheat - b_overheat

    def fmt_delta(val: float, unit: str, is_pct: bool = False, lower_is_better: bool = True) -> str:
        sign = "+" if val > 0 else ""
        text = f"{sign}{val:.2f}{unit}" if not is_pct else f"{sign}{val:.1f}%"
        color = "#f5f5f5" if abs(val) < 0.001 else ("#f5f5f5" if (val < 0 if lower_is_better else val > 0) else "#9a9a9a")
        return f'<span style="color: {color}; font-weight: 600;">{text}</span>'

    table_html = f"""
    <div style="background: #141414; border: 1px solid #2a2a2a; border-radius: 6px; overflow: hidden; margin-top: 14px;">
        <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 13px;">
            <thead>
                <tr style="border-bottom: 1px solid #2a2a2a; background: #181818; color: #9a9a9a;">
                    <th style="padding: 10px 16px; font-weight: 600; text-transform: uppercase; font-size: 11px; letter-spacing: 0.06em;">Metric</th>
                    <th style="padding: 10px 16px; font-weight: 600; text-transform: uppercase; font-size: 11px; letter-spacing: 0.06em;">Baseline ({baseline_label})</th>
                    <th style="padding: 10px 16px; font-weight: 600; text-transform: uppercase; font-size: 11px; letter-spacing: 0.06em; color: #d97757;">RL Agent (PPO)</th>
                    <th style="padding: 10px 16px; font-weight: 600; text-transform: uppercase; font-size: 11px; letter-spacing: 0.06em;">Difference</th>
                    <th style="padding: 10px 16px; font-weight: 600; text-transform: uppercase; font-size: 11px; letter-spacing: 0.06em;">Relative Change</th>
                </tr>
            </thead>
            <tbody style="font-family: 'JetBrains Mono', monospace;">
                <tr style="border-bottom: 1px solid #222222;">
                    <td style="padding: 10px 16px; font-family: -apple-system, sans-serif; color: #f5f5f5;">Total Energy</td>
                    <td style="padding: 10px 16px; color: #9a9a9a;">{b_energy:.1f} Wh</td>
                    <td style="padding: 10px 16px; color: #f5f5f5;">{p_energy:.1f} Wh</td>
                    <td style="padding: 10px 16px;">{fmt_delta(d_energy, " Wh", lower_is_better=True)}</td>
                    <td style="padding: 10px 16px;">{fmt_delta(pct_energy, "", is_pct=True, lower_is_better=True)}</td>
                </tr>
                <tr style="border-bottom: 1px solid #222222;">
                    <td style="padding: 10px 16px; font-family: -apple-system, sans-serif; color: #f5f5f5;">Pump &amp; Fan Energy</td>
                    <td style="padding: 10px 16px; color: #9a9a9a;">{b_pf_energy:.1f} Wh</td>
                    <td style="padding: 10px 16px; color: #f5f5f5;">{p_pf_energy:.1f} Wh</td>
                    <td style="padding: 10px 16px;">{fmt_delta(d_pf_energy, " Wh", lower_is_better=True)}</td>
                    <td style="padding: 10px 16px;">{fmt_delta(pct_pf_energy, "", is_pct=True, lower_is_better=True)}</td>
                </tr>
                <tr style="border-bottom: 1px solid #222222;">
                    <td style="padding: 10px 16px; font-family: -apple-system, sans-serif; color: #f5f5f5;">Carbon Emissions</td>
                    <td style="padding: 10px 16px; color: #9a9a9a;">{b_co2:.1f} g</td>
                    <td style="padding: 10px 16px; color: #f5f5f5;">{p_co2:.1f} g</td>
                    <td style="padding: 10px 16px;">{fmt_delta(d_co2, " g", lower_is_better=True)}</td>
                    <td style="padding: 10px 16px;">{fmt_delta(pct_co2, "", is_pct=True, lower_is_better=True)}</td>
                </tr>
                <tr style="border-bottom: 1px solid #222222;">
                    <td style="padding: 10px 16px; font-family: -apple-system, sans-serif; color: #f5f5f5;">Average Temperature</td>
                    <td style="padding: 10px 16px; color: #9a9a9a;">{b_avg_t:.2f} °C</td>
                    <td style="padding: 10px 16px; color: #f5f5f5;">{p_avg_t:.2f} °C</td>
                    <td style="padding: 10px 16px;">{fmt_delta(d_avg_t, " °C", lower_is_better=False)}</td>
                    <td style="padding: 10px 16px; color: #9a9a9a;">—</td>
                </tr>
                <tr style="border-bottom: 1px solid #222222;">
                    <td style="padding: 10px 16px; font-family: -apple-system, sans-serif; color: #f5f5f5;">Temperature Std Dev (σ)</td>
                    <td style="padding: 10px 16px; color: #9a9a9a;">{b_std_t:.2f} °C</td>
                    <td style="padding: 10px 16px; color: #f5f5f5;">{p_std_t:.2f} °C</td>
                    <td style="padding: 10px 16px;">{fmt_delta(d_std_t, " °C", lower_is_better=True)}</td>
                    <td style="padding: 10px 16px; color: #9a9a9a;">—</td>
                </tr>
                <tr style="border-bottom: 1px solid #222222;">
                    <td style="padding: 10px 16px; font-family: -apple-system, sans-serif; color: #f5f5f5;">Time in Band (55°C – 65°C)</td>
                    <td style="padding: 10px 16px; color: #9a9a9a;">{b_in_band:.1f}%</td>
                    <td style="padding: 10px 16px; color: #f5f5f5;">{p_in_band:.1f}%</td>
                    <td style="padding: 10px 16px;">{fmt_delta(d_in_band, "%", lower_is_better=False)}</td>
                    <td style="padding: 10px 16px; color: #9a9a9a;">—</td>
                </tr>
                <tr>
                    <td style="padding: 10px 16px; font-family: -apple-system, sans-serif; color: #f5f5f5;">Overheat Steps (T &gt; 65°C)</td>
                    <td style="padding: 10px 16px; color: #9a9a9a;">{b_overheat}</td>
                    <td style="padding: 10px 16px; color: #f5f5f5;">{p_overheat}</td>
                    <td style="padding: 10px 16px;">{fmt_delta(d_overheat, "", lower_is_better=True)}</td>
                    <td style="padding: 10px 16px; color: #9a9a9a;">—</td>
                </tr>
            </tbody>
        </table>
    </div>
    """
    return table_html


# -----------------------------------------------------------------------------
# Main Application Flow
# -----------------------------------------------------------------------------
def main() -> None:
    """Main Streamlit application entrypoint."""
    inject_monochrome_theme()

    # -------------------------------------------------------------------------
    # CHECK REQUIRED FILES (friendly error instead of stack trace)
    # -------------------------------------------------------------------------
    _, config_ok = _load_system_config()
    if not config_ok:
        st.error(
            f"Configuration file missing or unreadable: `{CONFIG_PATH.relative_to(PROJECT_ROOT)}`. "
            "Restore `configs/system_config.yaml` and reload the app."
        )
        st.stop()

    if not MODEL_PATH.exists():
        st.error(
            f"Trained PPO model not found: `{MODEL_PATH.relative_to(PROJECT_ROOT)}`. "
            "Ensure `rl/models/final_model.zip` is present and reload the app."
        )
        st.stop()

    # Load metadata-driven RL reward weights (never assume config overrides)
    alpha, beta, gamma = _get_rl_weights()
    idle_w = _get_idle_w()

    # -------------------------------------------------------------------------
    # SIDEBAR CONTROLS
    # -------------------------------------------------------------------------
    st.sidebar.markdown(
        """<div style="font-family: Georgia, serif; font-size: 17px; margin-bottom: 16px; color: #f5f5f5;">Simulation Setup</div>""",
        unsafe_allow_html=True
    )

    grid_options = {
        "Coal (1.10 kg CO₂/kWh)": "coal",
        "India (0.82 kg CO₂/kWh)": "india",
        "Solar (0.04 kg CO₂/kWh)": "solar",
    }
    selected_grid_label = st.sidebar.selectbox("POWER GRID", list(grid_options.keys()), index=1)
    grid_key = grid_options[selected_grid_label]
    emission_factor = GRID_FACTORS[grid_key]

    # Load-level slider
    _LEVEL_WATTS = {1: (300, 20), 2: (450, 35), 3: (600, 50), 4: (700, 65), 5: (800, 75)}
    load_level = st.sidebar.slider("LOAD LEVEL", min_value=1, max_value=5, value=3, step=1)
    _lw, _ld = _LEVEL_WATTS[load_level]
    st.sidebar.markdown(
        f"<div style='font-size:11px; color:#9a9a9a; margin-top:-6px; margin-bottom:4px;'>"
        f"Active: <b style='color:#f5f5f5'>{_lw} W</b> &nbsp;·&nbsp; Busy: <b style='color:#f5f5f5'>{_ld}%</b> of time"
        f"</div>",
        unsafe_allow_html=True
    )
    st.sidebar.markdown(
        "<div style='font-size:11px; color:#9a9a9a; margin-bottom:10px; font-style:italic;'>"
        "Agent was trained at level 3; other levels test generalisation."
        "</div>",
        unsafe_allow_html=True
    )

    baseline_selector = st.sidebar.selectbox("BEFORE CONTROLLER", ["Fixed-Full", "PID"], index=0)

    # -------------------------------------------------------------------------
    # COMPUTE SIMULATION DATA
    # -------------------------------------------------------------------------
    try:
        baseline_records, ppo_records = simulate_scenario(
            grid_name=grid_key,
            load_level=load_level,
            baseline_type=baseline_selector,
            total_steps=1000
        )
    except Exception as exc:
        logger.exception("Simulation failed")
        st.error(f"Could not run simulation with the current model/config: {exc}")
        st.stop()

    # -------------------------------------------------------------------------
    # MAIN HEADER
    # -------------------------------------------------------------------------
    st.markdown(
        """
        <div style="margin-bottom: 10px;">
            <div style="font-family: Georgia, serif; font-size: 26px; color: #f5f5f5;">Liquid Cooling Digital Twin</div>
            <div style="font-size: 13px; color: #9a9a9a; margin-top: 4px;">Simulated digital-twin comparison of fixed/PID baselines and autonomous PPO control</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.caption(PERSISTENT_CAPTION)

    # -------------------------------------------------------------------------
    # SECTION 1: SIMULATION (Client-Side Component)
    # -------------------------------------------------------------------------
    sim_html = build_simulation_html(
        baseline_records=baseline_records,
        ppo_records=ppo_records,
        baseline_label=baseline_selector,
        idle_w=idle_w,
    )
    components.html(sim_html, height=640, scrolling=True)

    # -------------------------------------------------------------------------
    # FORMULAS PANEL — alpha/beta/gamma from model metadata JSON; model path shown
    # -------------------------------------------------------------------------
    model_display = str(MODEL_PATH.relative_to(PROJECT_ROOT)) if MODEL_PATH.exists() else str(MODEL_PATH)
    st.markdown(
        f"""
        <div class="mono-panel" style="margin-top: 10px; font-family: 'JetBrains Mono', monospace; font-size: 12px; line-height: 1.65; color: #9a9a9a;">
            <div>dT/dt = (Q_heat - Q_pump - Q_fan - Q_ambient) / C</div>
            <div>Q_pump = 500 × pump,  Q_fan = 300 × fan,  Q_ambient = 4 × (T - 25)</div>
            <div>P_pump = 0.15 × pump^2.5,  P_fan = 0.10 × fan^3</div>
            <div style="color: #f5f5f5; font-weight: 600; padding: 2px 0;">
                CO2 = Energy × {emission_factor:.2f} kg/kWh  &nbsp;◀&nbsp; [{grid_key.upper()} GRID ACTIVE: {emission_factor:.2f} kg CO2/kWh]
            </div>
            <div>R = -α·E - β·C + γ·T  (α={alpha}, β={beta}, γ={gamma})  ·  model: {model_display}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------------------------------------------------------------
    # SECTION 2 & 3: Always shown below simulation
    # -------------------------------------------------------------------------
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)

    # SECTION 2
    st.markdown(
        """<div style="font-family: Georgia, serif; font-size: 20px; color: #f5f5f5; margin-bottom: 12px;">RL controls fan and pump speed</div>""",
        unsafe_allow_html=True
    )
    fig_pump, fig_fan = build_speed_charts(baseline_records, ppo_records, idle_w)
    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(fig_pump, use_container_width=True, config={"displayModeBar": False})
    with c_right:
        st.plotly_chart(fig_fan, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    # SECTION 3
    st.markdown(
        """<div style="font-family: Georgia, serif; font-size: 20px; color: #f5f5f5; margin-bottom: 12px;">Comparison</div>""",
        unsafe_allow_html=True
    )
    fig_temp = build_temp_comparison_chart(baseline_records, ppo_records)
    st.plotly_chart(fig_temp, use_container_width=True, config={"displayModeBar": False})

    metrics_html = calculate_metrics_table(baseline_records, ppo_records, baseline_selector)
    st.markdown(metrics_html, unsafe_allow_html=True)

    st.markdown(
        """<div style="font-family: Georgia, serif; font-size: 13px; color: #9a9a9a; margin-top: 12px; font-style: italic;">Simulated digital twin. Physical parameters are assumed, not measured.</div>""",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
