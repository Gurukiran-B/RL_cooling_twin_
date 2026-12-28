"""
Trains a PPO agent for the cooling digital twin with customizable grid, dynamic workload,
reproducible seeding, checkpointing, and optional pretrained weight initialization.
"""

import os
import sys
import csv
import json
import platform
import logging
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList

# Resolve repository root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from digital_twin.cooling_env import CoolingEnv

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("train_ppo")


class MixedGridWrapper(gym.Wrapper):
    """
    Gym wrapper that randomly samples a grid from [coal, india, solar] on every reset.
    """
    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.grids = ["coal", "india", "solar"]

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        grid = str(self.np_random.choice(self.grids))
        self.env.unwrapped.set_grid(grid)
        return self.env.reset(seed=seed, options=options)


class TrainingLoggingCallback(BaseCallback):
    """
    Custom callback for logging episode metrics and training progress to CSV.
    """
    
    def __init__(self, log_path: str, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.log_path = log_path
        self.current_ep_reward = 0.0
        self.current_ep_temps: List[float] = []
        self.current_ep_heat_loads: List[float] = []
        self.episodes_data: List[Dict[str, Any]] = []
        self.episode_count = 0
        
    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        reward = self.locals["rewards"][0]
        temp = float(info["current_temp"])
        heat_load = float(info.get("heat_load_w", 450.0))
        grid = str(info.get("grid_type", "unknown"))
        
        self.current_ep_reward += reward
        self.current_ep_temps.append(temp)
        self.current_ep_heat_loads.append(heat_load)
        
        done = self.locals["dones"][0]
        if done:
            self.episode_count += 1
            
            total_energy_kwh = float(info["total_energy_kwh"])
            total_co2_kg = float(info["total_co2_kg"])
            
            avg_temp = sum(self.current_ep_temps) / len(self.current_ep_temps) if self.current_ep_temps else 0.0
            max_temp = max(self.current_ep_temps) if self.current_ep_temps else 0.0
            avg_heat_load = sum(self.current_ep_heat_loads) / len(self.current_ep_heat_loads) if self.current_ep_heat_loads else 0.0
            avg_reward = self.current_ep_reward / len(self.current_ep_temps) if self.current_ep_temps else 0.0
            
            energy_wh = total_energy_kwh * 1000.0
            co2_g = total_co2_kg * 1000.0
            
            self.episodes_data.append({
                "episode": self.episode_count,
                "timestep": self.num_timesteps,
                "avg_reward": avg_reward,
                "energy_wh": energy_wh,
                "co2_g": co2_g,
                "avg_temp": avg_temp,
                "max_temp": max_temp,
                "grid": grid,
                "heat_load": avg_heat_load
            })
            
            if self.episode_count % 10 == 0:
                logger.info(
                    "Episode %d | Grid: %s | Reward: %.4f | Temp: %.2fC | Heat: %.1fW | CO2: %.2fg | Energy: %.2fWh",
                    self.episode_count, grid, avg_reward, avg_temp, avg_heat_load, co2_g, energy_wh
                )
                
            self.current_ep_reward = 0.0
            self.current_ep_temps = []
            self.current_ep_heat_loads = []
            
        return True
        
    def _on_training_end(self) -> None:
        fieldnames = [
            "episode", "timestep", "avg_reward", "energy_wh",
            "co2_g", "avg_temp", "max_temp", "grid", "heat_load"
        ]
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.episodes_data:
                writer.writerow(row)
        logger.info("Saved episode training telemetry to %s", self.log_path)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for PPO training."""
    parser = argparse.ArgumentParser(description="Train PPO Agent for Cooling Digital Twin")
    parser.add_argument(
        "--grid",
        choices=["india", "coal", "solar", "mixed"],
        default="india",
        help="Target grid environment or 'mixed' for random sampling on reset (default: india)"
    )
    parser.add_argument(
        "--workload",
        choices=["constant", "cyclic"],
        default="cyclic",
        help="Machine workload profile (default: cyclic)"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=500000,
        help="Total training timesteps (default: 500000)"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Training hardware device (default: cpu)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for environment and PPO model (default: 0)"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Override RL energy penalty weight alpha (default: from config)"
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="Override RL carbon penalty weight beta (default: from config)"
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Override RL thermal comfort weight gamma (default: from config)"
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Unique identifier for model artifacts and logs (default: v2_{grid}_{workload}[_aX_bY_gZ])"
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="Optional path to pretrained model to load policy weights from (default: none)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    config_path = PROJECT_ROOT / "configs" / "system_config.yaml"
    models_dir = PROJECT_ROOT / "rl" / "models"
    logs_dir = PROJECT_ROOT / "data" / "logs"

    # 1. Initialize environment
    base_env = CoolingEnv(config_path=str(config_path))
    
    # Apply alpha, beta, gamma overrides to environment
    override_tags = []
    if args.alpha is not None:
        base_env.alpha = float(args.alpha)
        override_tags.append(f"a{args.alpha}")
    if args.beta is not None:
        base_env.beta = float(args.beta)
        override_tags.append(f"b{args.beta}")
    if args.gamma is not None:
        base_env.gamma = float(args.gamma)
        override_tags.append(f"g{args.gamma}")

    suffix = f"_{'_'.join(override_tags)}" if override_tags else ""
    default_run_name = f"v2_{args.grid}_{args.workload}{suffix}"
    run_name = args.run_name or default_run_name
    
    checkpoints_dir = models_dir / "checkpoints" / run_name
    
    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    # Always save with an explicit .zip extension, even when run_name contains dots (e.g. a0.1_b2.0)
    run_stem = run_name[:-4] if run_name.endswith(".zip") else run_name
    model_filename = f"ppo_{run_stem}.zip"
    final_model_path = models_dir / model_filename
    if final_model_path.exists():
        raise FileExistsError(
            f"Target model file '{final_model_path}' already exists. "
            f"Specify a unique --run-name to avoid overwriting existing models."
        )

    # Set default workload profile
    base_env.workload_profile = args.workload
    base_env.active_workload_profile = args.workload

    if args.grid == "mixed":
        grid_env = MixedGridWrapper(base_env)
    else:
        base_env.set_grid(args.grid)
        grid_env = base_env

    # TimeLimit(1000) for training only
    env = TimeLimit(grid_env, max_episode_steps=1000)

    # 2. Callbacks
    log_csv_path = logs_dir / f"train_{run_name}.csv"
    logging_callback = TrainingLoggingCallback(log_path=str(log_csv_path))
    checkpoint_callback = CheckpointCallback(
        save_freq=100000,
        save_path=str(checkpoints_dir),
        name_prefix=f"ppo_{run_name}"
    )
    callbacks = CallbackList([logging_callback, checkpoint_callback])

    # 3. PPO Model initialization (hyperparameters read from config with legacy defaults)
    rl_cfg = base_env.config.get("rl", {})
    learning_rate = float(rl_cfg.get("learning_rate", 0.0005))
    clip_range = float(rl_cfg.get("clip_range", 0.1))
    gamma_discount = float(rl_cfg.get("gamma_discount", 0.98))
    batch_size = 64  # Kept at 64 to match final_model training run
    n_steps = 2048

    logger.info("Initializing PPO model on device '%s' with seed %d...", args.device, args.seed)
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        clip_range=clip_range,
        gamma=gamma_discount,
        batch_size=batch_size,
        n_steps=n_steps,
        seed=args.seed,
        verbose=0,
        device=args.device
    )

    # 4. Optional Pretrained Weight Loading
    if args.pretrained:
        logger.info("Loading pretrained policy weights from '%s'...", args.pretrained)
        pretrained_model = PPO.load(args.pretrained, device=args.device)
        pretrained_dict = pretrained_model.policy.state_dict()
        target_dict = model.policy.state_dict()
        
        for param_name, param_tensor in pretrained_dict.items():
            if param_name in target_dict:
                if target_dict[param_name].shape != param_tensor.shape:
                    raise ValueError(
                        f"Shape mismatch for parameter '{param_name}': "
                        f"target model has shape {target_dict[param_name].shape}, "
                        f"pretrained model has shape {param_tensor.shape}."
                    )
            else:
                raise ValueError(
                    f"Parameter '{param_name}' from pretrained model not found in target model policy."
                )
        model.policy.load_state_dict(pretrained_dict)
        logger.info("Pretrained policy state_dict loaded successfully.")

    # 5. Execute Training (NO evaluation inside this file)
    logger.info(
        "Starting PPO training (Run: %s | Grid: %s | Workload: %s | Timesteps: %d)...",
        run_name, args.grid, args.workload, args.timesteps
    )
    model.learn(total_timesteps=args.timesteps, callback=callbacks)

    # 6. Save final trained model (explicit .zip binary handle avoids dot-suffix truncation in SB3)
    with open(final_model_path, "wb") as fh:
        model.save(fh)
    logger.info("Model saved successfully: %s", final_model_path)

    # 6b. Save training metadata JSON next to the model
    metadata_path = final_model_path.with_name(f"{final_model_path.stem}_metadata.json")
    metadata = {
        "model_file": final_model_path.name,
        "run_name": run_name,
        "grid": args.grid,
        "workload": args.workload,
        "reward_weights": {
            "alpha": float(base_env.alpha),
            "beta": float(base_env.beta),
            "gamma": float(base_env.gamma),
        },
        "timesteps_requested": int(args.timesteps),
        "timesteps_completed": int(model.num_timesteps),
        "seed": int(args.seed),
        "pretrained_used": bool(args.pretrained),
        "pretrained_path": str(args.pretrained) if args.pretrained else None,
        "hyperparameters": {
            "policy": "MlpPolicy",
            "learning_rate": learning_rate,
            "clip_range": clip_range,
            "gamma_discount": gamma_discount,
            "batch_size": batch_size,
            "n_steps": n_steps,
            "n_epochs": int(model.n_epochs),
            "gae_lambda": float(model.gae_lambda),
            "ent_coef": float(model.ent_coef),
            "vf_coef": float(model.vf_coef),
            "max_grad_norm": float(model.max_grad_norm),
        },
        "library_versions": {
            "python": platform.python_version(),
            "stable_baselines3": stable_baselines3.__version__,
            "gymnasium": gym.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "date": datetime.now(timezone.utc).isoformat(),
    }
    with open(metadata_path, "w", encoding="utf-8") as mf:
        json.dump(metadata, mf, indent=2)
    logger.info("Saved training metadata JSON: %s", metadata_path)

    # 7. Print summary and evaluation instructions
    ep_data = logging_callback.episodes_data
    if ep_data:
        first_ep = ep_data[0]
        final_ep = ep_data[-1]
        first_reward = first_ep["avg_reward"]
        final_reward = final_ep["avg_reward"]
        first_co2 = first_ep["co2_g"]
        final_co2 = final_ep["co2_g"]
        first_temp = first_ep["avg_temp"]
        final_temp = final_ep["avg_temp"]
        improvement_pct = ((final_reward - first_reward) / abs(first_reward) * 100.0) if first_reward != 0 else 0.0
    else:
        first_reward = final_reward = first_co2 = final_co2 = first_temp = final_temp = improvement_pct = 0.0

    print("\n================================")
    print("TRAINING COMPLETE")
    print("================================")
    print(f"Run Name     : {run_name}")
    print(f"Grid         : {args.grid}")
    print(f"Workload     : {args.workload}")
    print(f"Episodes     : {len(ep_data)}")
    print(f"First reward : {first_reward:.4f}")
    print(f"Final reward : {final_reward:.4f}")
    print(f"First CO2    : {first_co2:.4f}g")
    print(f"Final CO2    : {final_co2:.4f}g")
    print(f"First temp   : {first_temp:.2f}C")
    print(f"Final temp   : {final_temp:.2f}C")
    print(f"Improvement  : {improvement_pct:.2f}%")
    print(f"Model saved  : {final_model_path}")
    print("================================\n")
    print("To evaluate performance against baselines, run:")
    print(f"python evaluation/evaluate.py --grid {args.grid if args.grid != 'mixed' else 'india'} --workload {args.workload} --model-path {final_model_path}")


if __name__ == "__main__":
    main()
