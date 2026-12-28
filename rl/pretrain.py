"""
Pretrains a PPO agent using Behavioral Cloning from a PID controller baseline.
"""

import os
import sys
import logging
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# STEP 1 — Import correctly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from digital_twin.cooling_env import CoolingEnv
from controllers.pid_baseline import PIDController, clip

def collect_demonstrations(
    env: CoolingEnv, 
    steps: int = 3000, 
    setpoint: float = 60.0,
    kp: float = 5.0,
    ki: float = 0.1,
    kd: float = 2.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collect demonstrations from a PID controller interacting with the environment.
    
    Args:
        env: The gymnasium environment.
        steps: Total number of steps to collect.
        setpoint: Target temperature for PID.
        kp: PID proportional gain.
        ki: PID integral gain.
        kd: PID derivative gain.
        
    Returns:
        Tuple of (demo_states, demo_actions) as numpy arrays.
    """
    controller = PIDController(Kp=kp, Ki=ki, Kd=kd, setpoint=setpoint)
    demo_states = []
    demo_actions = []
    
    obs, info = env.reset()
    
    for step in range(1, steps + 1):
        if step % 500 == 0:
            logger.info("Collecting demos... step %d/%d", step, steps)
            
        current_temp = env.current_temp
        pid_output = controller.compute(current_temp, dt=1.0)
        
        pump_speed = clip(pid_output / 100.0, 0.0, 1.0)
        fan_speed  = clip(pid_output / 150.0, 0.0, 1.0)
        action = np.array([pump_speed, fan_speed], dtype=np.float32)
        
        demo_states.append(obs)
        demo_actions.append(action)
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        if terminated or truncated:
            obs, info = env.reset()
            controller.reset()
            
    return np.array(demo_states), np.array(demo_actions)

def behavioral_cloning(
    model: PPO, 
    demo_states: np.ndarray, 
    demo_actions: np.ndarray, 
    epochs: int = 200,
    lr: float = 1e-3
) -> float:
    """
    Train PPO policy network via supervised learning to clone PID behavior.
    
    Args:
        model: Uninitialized PPO model.
        demo_states: Numpy array of collected states.
        demo_actions: Numpy array of collected actions.
        epochs: Number of training epochs.
        lr: Learning rate for Adam optimizer.
        
    Returns:
        Final MSE loss as a float.
    """
    obs_tensor = torch.FloatTensor(demo_states).to(model.device)
    action_tensor = torch.FloatTensor(demo_actions).to(model.device)
    
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    
    final_loss = 0.0
    for epoch in range(1, epochs + 1):
        features = model.policy.extract_features(obs_tensor)
        latent_pi, _ = model.policy.mlp_extractor(features)
        predicted = model.policy.action_net(latent_pi)
        loss = loss_fn(predicted, action_tensor)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        final_loss = loss.item()
        if epoch % 20 == 0:
            logger.info("Epoch %d/%d | Loss: %.6f", epoch, epochs, final_loss)
            
    return final_loss

def validate_agent(
    env: CoolingEnv, 
    model: PPO, 
    steps: int = 200
) -> Tuple[float, float, float]:
    """
    Validate the pretrained agent by running it in the environment.
    
    Args:
        env: The gymnasium environment.
        model: Pretrained PPO model.
        steps: Number of steps for validation.
        
    Returns:
        Tuple of (average_temp, total_energy_kwh, total_co2_kg).
    """
    obs, info = env.reset()
    
    temp_history = []
    
    for _ in range(steps):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        temp_history.append(env.current_temp)
        
        if terminated or truncated:
            obs, info = env.reset()
            
    avg_temp = sum(temp_history) / len(temp_history) if temp_history else 0.0
    total_energy = env.total_energy_kwh
    total_co2 = env.total_co2_kg
    
    logger.info("Validation complete. Compare with PID baseline (india): Energy=0.1324kWh CO2=0.0940kg")
    
    return avg_temp, total_energy, total_co2

def save_artifacts(
    model: PPO, 
    demo_states: np.ndarray, 
    demo_actions: np.ndarray,
    project_root: str
) -> Tuple[str, str, str]:
    """
    Save the pretrained model and collected demo data.
    
    Args:
        model: Pretrained PPO model.
        demo_states: States array.
        demo_actions: Actions array.
        project_root: Root directory of the project.
        
    Returns:
        Paths to the saved model, demo states, and demo actions.
    """
    models_dir = os.path.join(project_root, "rl", "models")
    logs_dir = os.path.join(project_root, "data", "logs")
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, "pretrained_cooling")
    model.save(model_path)
    logger.info("Pretrained model saved: rl/models/pretrained_cooling")
    
    states_path = os.path.join(logs_dir, "demo_states.npy")
    actions_path = os.path.join(logs_dir, "demo_actions.npy")
    
    np.save(states_path, demo_states)
    np.save(actions_path, demo_actions)
    logger.info("Demo data saved to data/logs/")
    
    return model_path, states_path, actions_path

def main() -> None:
    """Main execution function."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(project_root, "configs", "system_config.yaml")
    
    env = CoolingEnv(config_path=config_path)
    
    # STEP 2: Collect PID Demonstrations
    demo_states, demo_actions = collect_demonstrations(
        env=env,
        steps=3000,
        setpoint=60.0,
        kp=5.0,
        ki=0.1,
        kd=2.0
    )
    
    # STEP 3: Initialize PPO Agent
    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        learning_rate=0.0005,
        clip_range=0.1,
        gamma=0.98,
        batch_size=48,
        n_steps=2048
    )
    
    # STEP 4: Behavioral Cloning
    final_loss = behavioral_cloning(
        model=model,
        demo_states=demo_states,
        demo_actions=demo_actions,
        epochs=200,
        lr=1e-3
    )
    
    # STEP 5: Validate pretrained agent
    val_env = CoolingEnv(config_path=config_path)
    val_avg_temp, val_energy, val_co2 = validate_agent(val_env, model, steps=200)
    
    # STEP 6 & 7: Save model and demo data
    save_artifacts(
        model=model,
        demo_states=demo_states,
        demo_actions=demo_actions,
        project_root=project_root
    )
    
    # STEP 8: Print final summary
    print("================================")
    print("PRETRAINING COMPLETE")
    print("================================")
    print(f"Demos collected : {len(demo_states)}")
    print(f"Epochs trained  : {200}")
    print(f"Final BC loss   : {final_loss:.6f}")
    print(f"Validation temp : {val_avg_temp:.2f} C")
    print(f"Validation CO2  : {val_co2 * 1000:.4f}g")
    print(f"Model saved     : rl/models/pretrained_cooling")
    print("================================")

if __name__ == "__main__":
    main()
