---
title: Carbon-Aware Cooling Digital Twin
colorFrom: gray
colorTo: red
sdk: streamlit
sdk_version: "1.56.0"
python_version: "3.12"
app_file: visualization/dashboard.py
pinned: false
---

# Carbon-Aware Cooling Digital Twin

A PPO reinforcement-learning controller for pump and fan speed that accounts for energy, temperature, and the grid's carbon intensity, trained in a simulated digital-twin model.

<!-- Uncomment and add your URL after deploying on Streamlit Community Cloud -->
<!-- **Live Demo:** [Interactive Dashboard on Streamlit Cloud](https://your-app-name.streamlit.app) -->

<!-- ![Dashboard screenshot](docs/dashboard.png) -->

## Architecture

```mermaid
flowchart LR
    CFG["configs/system_config.yaml"] --> ENV["CoolingEnv\n(Gymnasium Simulation)\n• Heat balance (dt = 1.0 s)\n• Pump (s^2.5) & Fan (s^3.0) power\n• CO2 = energy × emission factor"]
    ENV -->|"6-dim state:\nT, dT/dt, pump, fan,\npower_kW, emission_factor"| PPO["PPO Agent\n(MlpPolicy)\nfinal_model.zip"]
    PPO -->|"2-dim action:\npump_speed, fan_speed ∈ [0, 1]"| ENV
    ENV --> EVAL["Evaluation Harness\nFixed-Full | PID | PID-AW | PPO"]
    PPO --> DASH["Streamlit Dashboard\n(Interactive Comparison)"]
    ENV --> DASH
    FUT["Future Work (Not Implemented)\nESP32 Sensors / MQTT"] -.-> ENV

    style FUT stroke-dasharray: 5 5,stroke:#888,fill:#f9f9f9,color:#666
```

## Why this matters

- Liquid-cooled equipment uses continuous pump and fan power; running actuators too fast wastes electricity and too slowly risks overheating.
- Static PID loops react only to temperature and ignore how carbon-intensive the electricity supply is.
- Testing reinforcement-learning control in a simulation avoids risking physical equipment during training.

## What it does

- Simulates a first-order thermal cooling loop (`dt = 1.0 s`) with nonlinear pump (`speed^2.5`) and fan (`speed^3.0`) power curves and cyclic heat loads.
- Trains a continuous-action PPO agent (`MlpPolicy`) over a 6-dim observation (`[T, dT/dt, pump, fan, power_kW, emission_factor]`) and 2-dim action (`[pump_speed, fan_speed]`).
- Benchmarks PPO against Fixed-Full, PID, and anti-windup PID (PID-AW) using a standardized multi-seed evaluator that writes model-tagged JSON reports with mean and standard deviation.
- Serves an interactive Streamlit dashboard comparing baseline and PPO behavior across grids and load levels.

## How it works

```mermaid
flowchart LR
    A["1. Observe State\n(6 values)"] --> B["2. Choose Action\n(pump & fan speed)"]
    B --> C["3. Physics Step\n(ΔT, power, CO2)"]
    C --> D["4. Compute Reward\n(energy, CO2, temp)"]
    D --> E["5. Update PPO Policy\n(during training)"]
    E --> A
```

| Interface | Values |
|---|---|
| State | Temperature (C), temperature rate dT/dt (C/s), last pump speed, last fan speed, total power (kW), grid emission factor (kg CO2/kWh) |
| Actions | Continuous pump speed and fan speed, each in the range 0 to 1 |
| Reward | Penalizes energy and carbon use, rewards temperatures at or below the safe temperature, penalizes overheating, and applies a terminal penalty at 90 C |

The final-model reward formula is:

```text
reward = -0.1 * step_energy_kWh * 1000 - 2.0 * step_CO2_kg * 1000 + comfort_reward - 50 at termination
```

For temperature at or below 60 C, `comfort_reward = 0.1 * (1 - 0.02 * (60 - temperature))`; above 60 C, `comfort_reward = -0.1 * (temperature - 60) * 0.1`.

## Results

India grid (`0.82 kg CO2/kWh`), cyclic workload, 5 scenarios (seeds `0`–`4`, 1,000 steps each), single training seed (`0`). Numbers come directly from `data/logs/eval_india_cyclic.json`:

| Controller | Total Energy (kWh) | Pump+Fan Energy (kWh) | Time in 55–65 C Band | Temp Std Dev (C) | Overheat Steps (T > 65 C) |
|---|---:|---:|---:|---:|---:|
| Fixed-Full | 0.1944 | 0.0694 | 2.56% | 9.27 | 20.8 |
| PID | 0.1354 | 0.0104 | 38.48% | 6.36 | 270.6 |
| PID with anti-windup | 0.1345 | 0.0095 | 54.12% | 5.01 | 126.6 |
| PPO (`final_model.zip`) | 0.1348 | 0.0098 | 96.80% | 1.98 | 32.0 |

PPO matches the best PID on energy and controls temperature much more tightly; its pump/fan energy on coal (`0.0090 kWh`, `data/logs/eval_coal_cyclic.json`) is lower than on solar (`0.0115 kWh`, `data/logs/eval_solar_cyclic.json`).

![Time in band](docs/figures/results_band.png)
*Time in band for India cyclic evaluation: simulation, single training seed, 5 scenarios.*

![PPO energy by grid](docs/figures/results_energy_by_grid.png)
*PPO pump-and-fan energy across grids: simulation, single training seed, 5 scenarios.*

![India trajectories](docs/figures/trajectory_india.png)
*Temperature and actuator trajectories for seed 0, cyclic, load level 3: simulation, single training seed.*

![Coal and solar trajectories](docs/figures/trajectory_coal_vs_solar.png)
*PPO trajectories on coal versus solar for seed 0, cyclic, load level 3: simulation, single training seed.*

![Training curve](docs/figures/training_curve.png)
*Episode reward rolling mean from the final-model training log: simulation, single training seed.*

## Quick start (Python 3.12)

```bash
# Install
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run tests
python -m pytest -q

# Run evaluation
python evaluation/evaluate.py --grid all --workload cyclic --model-path rl/models/final_model.zip

# Run dashboard
python -m streamlit run visualization/dashboard.py

# Generate figures
make figures
```

## Project structure

```text
.github/workflows/ci.yml              CI test workflow (Python 3.12)
configs/system_config.yaml            Thermal, workload, and RL config
controllers/pid_baseline.py           PID and PID anti-windup controllers
data/logs/eval_india_cyclic.json      Benchmark JSON (India, cyclic)
data/logs/eval_coal_cyclic.json       Benchmark JSON (Coal, cyclic)
data/logs/eval_solar_cyclic.json      Benchmark JSON (Solar, cyclic)
data/logs/train_final_model.csv       Training log for final_model.zip
digital_twin/cooling_env.py           Active Gymnasium cooling environment
digital_twin/digital_twin.py          Legacy twin imported by pid_baseline.py
docs/AUDIT.md                         Verification checklist and audit notes
evaluation/evaluate.py                Standardized benchmark harness
rl/models/final_model.zip             Deployed PPO policy
rl/models/final_model_metadata.json   Training metadata and SHA-256 hash
rl/pretrain.py                        Optional BC script (unused for final_model)
rl/train_ppo.py                       PPO training script
tests/                                Unit, regression, and smoke tests
visualization/dashboard.py            Streamlit dashboard entrypoint
DEPLOY.md                             Deployment steps
Makefile                              Shortcut targets (setup/test/evaluate/dashboard/figures)
requirements.txt                      Pinned dependencies (CPU PyTorch)
```

## Scope and limits

- Simulation only; no real equipment is controlled or connected.
- Physical parameters, workload profiles, and static grid emission factors are assumed and uncalibrated.
- Single training seed (`0`) was used for `final_model.zip`; multi-seed training variance is not measured.
- Trained only at cyclic load level 3 (`600 W` active, `50%` duty); other dashboard load levels test out-of-distribution generalization.
- No hardware, ESP32, or MQTT integration is included (future work).
- Full audit checklist, findings, and open decisions are recorded in [docs/AUDIT.md](docs/AUDIT.md).

## Tech stack

Python, Gymnasium, Stable-Baselines3, PyTorch, NumPy, Streamlit, Plotly, pytest, GitHub Actions.

## Team

B. Gurukiran, Heena Kouser, Indushree H., Deeptikanta Panigrahi — HKBK College of Engineering, Dept. of CSE. Guide: Dr. M. Vilasini.
