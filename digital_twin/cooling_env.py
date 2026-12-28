import logging
from typing import Dict, Any, Tuple, Optional

import gymnasium as gym
import numpy as np
import yaml

# Configure logger
logger = logging.getLogger(__name__)

# Constants
SECONDS_PER_HOUR = 3600.0
OPEN_LOOP_LITRES_PER_HOUR = 5.0
REWARD_SCALE_ENERGY = 1000.0
REWARD_SCALE_CARBON = 1000.0
TERMINAL_PENALTY = 50.0


class CoolingEnv(gym.Env):
    """
    Simulated digital-twin model of a liquid-cooled machine.

    Uses assumed engineering parameters (not measured from physical hardware):
    - First-order thermal ODE with Euler integration (dt = 1.0 s)
    - Nonlinear actuator power curves (pump speed^2.5, fan speed^3.0)
    - Simulated Scope 2-style grid carbon accounting with static emission factors
    """
    
    def __init__(self, config_path: str = "configs/system_config.yaml"):
        """
        Initialize the Cooling Environment.
        
        Args:
            config_path: Path to the YAML configuration file.
        """
        super().__init__()
        
        # 1. Load Configuration
        self.config_path = config_path
        self._load_config()
        
        # Grid emission factors (CEA 2023 official figures)
        self.emission_factors = {
            "coal":  1.10,    # kg CO2/kWh
            "india": 0.82,    # kg CO2/kWh
            "solar": 0.04,    # kg CO2/kWh
            "wind":  0.011    # kg CO2/kWh
        }
        self.grid_type = self.config.get("carbon", {}).get("grid_type", "india")
        if self.grid_type not in self.emission_factors:
            logger.warning("Unknown grid type %s, defaulting to india", self.grid_type)
            self.grid_type = "india"
        self.emission_factor = self.emission_factors[self.grid_type]
        
        # 2. Spaces definition
        # Action space: [pump_speed, fan_speed] continuous in [0.0, 1.0]
        # Continuous because real motors don't have discrete steps.
        self.action_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(2,), dtype=np.float32
        )
        
        # Observation space:
        # [current_temp, temp_rate_of_change (dT/dt), pump_speed, fan_speed, 
        #  total_power_kw, emission_factor]
        self.observation_space = gym.spaces.Box(
            low=np.array([0.0, -2.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([150.0, 2.0, 1.0, 1.0, 1.0, 1.5], dtype=np.float32),
            dtype=np.float32
        )
        
        # 3. Tracking metrics
        self.total_energy_kwh = 0.0
        self.total_co2_kg = 0.0
        self.total_water_saved = 0.0
        self.timestep = 0
        self.open_loop_waste_per_step = OPEN_LOOP_LITRES_PER_HOUR / SECONDS_PER_HOUR
        
        # State variables
        self.current_temp = self.initial_temp
        self.dT_dt = 0.0
        self.prev_pump_speed = 0.0
        self.prev_fan_speed = 0.0
        self.current_power_kw = self.base_power_kw
        
    def _load_config(self) -> None:
        """Loads configuration from YAML file, with fallbacks to realistic values."""
        try:
            with open(self.config_path, "r") as f:
                self.config = yaml.safe_load(f) or {}
        except Exception as e:
            logger.error("Failed to load config from %s: %s", self.config_path, e)
            self.config = {}
            
        machine = self.config.get("machine", {})
        cooling = self.config.get("cooling", {})
        rl = self.config.get("rl", {})
        
        # Physical parameters with fallbacks
        self.max_temp = float(machine.get("max_temp", 90.0))
        self.safe_temp = float(machine.get("safe_temp", 60.0))
        self.initial_temp = float(machine.get("initial_temp", 75.0))
        self.ambient_temp = float(machine.get("ambient_temp", 25.0))
        self.heat_gen_watts = float(machine.get("heat_gen_watts", 450.0))
        self.ambient_loss_coeff = float(machine.get("ambient_loss_coeff", 4.0))
        self.thermal_capacity = float(machine.get("thermal_capacity", 1200.0))
        self.base_power_kw = float(machine.get("base_power_kw", 0.45))
        
        self.pump_max_cooling = float(cooling.get("pump_max_cooling", 500.0))
        self.fan_max_cooling = float(cooling.get("fan_max_cooling", 300.0))
        self.pump_max_power_kw = float(cooling.get("pump_max_power_kw", 0.15))
        self.fan_max_power_kw = float(cooling.get("fan_max_power_kw", 0.10))
        
        # RL Weights
        self.alpha = float(rl.get("alpha", 0.4))
        self.beta = float(rl.get("beta", 0.4))
        self.gamma = float(rl.get("gamma", 0.2))

        # Dynamic Workload (idle/active values are ASSUMED, not measured)
        workload_cfg = self.config.get("workload", {})
        self.workload_profile = str(workload_cfg.get("profile", "constant"))
        self.workload_idle_w = float(workload_cfg.get("idle_w", 150.0))
        self.workload_active_w = float(workload_cfg.get("active_w", 600.0))
        self.workload_duty = float(workload_cfg.get("duty", 0.5))
        self.workload_period_steps = list(workload_cfg.get("period_steps", [200, 400]))
        self.active_workload_profile = self.workload_profile
        self.current_period = 300
        self.current_phase = 0

        # Preserve immutable config defaults so reset() prevents state leakage
        self._default_heat_gen_watts = self.heat_gen_watts
        self._default_workload_active_w = self.workload_active_w
        self._default_workload_duty = self.workload_duty

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one timestep (1 second) of the environment.
        
        Args:
            action: Array containing [pump_speed, fan_speed] in range [0, 1]
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info_dict)
        """
        # Ensure inputs are valid floats bounded [0, 1]
        pump_speed = float(np.clip(action[0], 0.0, 1.0))
        fan_speed = float(np.clip(action[1], 0.0, 1.0))
        
        dt = 1.0  # 1 second timestep
        
        # ── 1. THERMAL PHYSICS ──────────────────────────────────
        # Dynamic workload: idle/active values are ASSUMED, not measured
        if self.active_workload_profile == "cyclic":
            if ((self.timestep + self.current_phase) % self.current_period) < (self.workload_duty * self.current_period):
                current_heat_w = self.workload_active_w
            else:
                current_heat_w = self.workload_idle_w
        else:
            current_heat_w = self.heat_gen_watts

        q_pump = self.pump_max_cooling * pump_speed
        q_fan = self.fan_max_cooling * fan_speed
        q_ambient = self.ambient_loss_coeff * (self.current_temp - self.ambient_temp)
        
        net_heat_power_watts = current_heat_w - (q_pump + q_fan + q_ambient)
        self.dT_dt = net_heat_power_watts / self.thermal_capacity
        
        self.current_temp += self.dT_dt * dt
        self.current_temp = float(np.clip(self.current_temp, self.ambient_temp, self.max_temp))
        
        # ── 2. POWER CONSUMPTION ─────────────────────────────────
        # Affinity laws: pump power scales as speed^2.5, fan power as speed^3
        pump_power_kw = self.pump_max_power_kw * (pump_speed ** 2.5)
        fan_power_kw = self.fan_max_power_kw * (fan_speed ** 3.0)
        self.current_power_kw = self.base_power_kw + pump_power_kw + fan_power_kw
        
        step_energy_kwh = self.current_power_kw * (dt / SECONDS_PER_HOUR)
        self.total_energy_kwh += step_energy_kwh
        
        # ── 3. CARBON ACCOUNTING ─────────────────────────────────
        step_co2_kg = step_energy_kwh * self.emission_factor
        self.total_co2_kg += step_co2_kg
        
        # ── 4. WATER TRACKING ────────────────────────────────────
        self.total_water_saved += self.open_loop_waste_per_step
        
        # ── 5. REWARD FUNCTION ───────────────────────────────────
        # Normalize quantities slightly for reasonable reward ranges
        energy_penalty = self.alpha * step_energy_kwh * REWARD_SCALE_ENERGY
        carbon_penalty = self.beta * step_co2_kg * REWARD_SCALE_CARBON
        
        if self.current_temp <= self.safe_temp:
            # Reward safe temp BUT penalize overcooling
            # Agent should not waste energy cooling below setpoint
            undershoot = self.safe_temp - self.current_temp
            comfort_reward = self.gamma * (1.0 - (undershoot * 0.02))
        else:
            # Penalize overheating progressively
            overshoot = self.current_temp - self.safe_temp
            comfort_reward = -self.gamma * overshoot * 0.1
            
        reward = -energy_penalty - carbon_penalty + comfort_reward
        
        # Terminal penalty if temp exceeds max
        terminated = bool(self.current_temp >= self.max_temp)
        terminal_term = -TERMINAL_PENALTY if terminated else 0.0
        reward += terminal_term

        truncated = False
        
        # Update previous speeds
        self.prev_pump_speed = pump_speed
        self.prev_fan_speed = fan_speed
        
        # ── 6. STATE & INFO ──────────────────────────────────────
        state = self._get_obs()
        
        info = {
            "current_temp": self.current_temp,
            "pump_speed": pump_speed,
            "fan_speed": fan_speed,
            "pump_power_kw": pump_power_kw,
            "fan_power_kw": fan_power_kw,
            "total_power_kw": self.current_power_kw,
            "energy_kwh": step_energy_kwh,
            "co2_kg": step_co2_kg,
            "total_energy_kwh": self.total_energy_kwh,
            "total_co2_kg": self.total_co2_kg,
            "water_saved_L": self.total_water_saved,
            "reward": float(reward),
            "reward_energy": float(-energy_penalty),
            "reward_carbon": float(-carbon_penalty),
            "reward_comfort": float(comfort_reward),
            "reward_terminal": float(terminal_term),
            "grid_type": self.grid_type,
            "emission_factor": self.emission_factor,
            "timestep": self.timestep,
            "dT_dt": self.dT_dt,
            "comfort_score": float(comfort_reward),
            "heat_load_w": float(current_heat_w)
        }
        
        self.timestep += 1
        
        return state, float(reward), terminated, truncated, info

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to a randomized initial state for generalization.
        
        Args:
            seed: Optional seed for the random number generator.
            options: Optional dictionary of options.
            
        Returns:
            Tuple of (initial_observation, info_dict)
        """
        super().reset(seed=seed)
        
        # Support options dict: initial_temp overrides random start, heat_load_w sets heat_gen_watts.
        # Restore config default when omitted to prevent cross-episode leakage.
        if options is not None and "heat_load_w" in options:
            self.heat_gen_watts = float(options["heat_load_w"])
        else:
            self.heat_gen_watts = self._default_heat_gen_watts

        # Load level (1-5): sets active_w and duty for cyclic workload.
        # Level 3 reproduces the original default (600 W, 0.50).
        # Restore config defaults when load_level is omitted.
        _LOAD_LEVELS = {
            1: (300.0, 0.20),
            2: (450.0, 0.35),
            3: (600.0, 0.50),
            4: (700.0, 0.65),
            5: (800.0, 0.75),
        }
        if options is not None and "load_level" in options:
            load_level = int(options["load_level"])
            load_level = max(1, min(5, load_level))
            self.workload_active_w, self.workload_duty = _LOAD_LEVELS[load_level]
        else:
            self.workload_active_w = self._default_workload_active_w
            self.workload_duty = self._default_workload_duty

        # Workload profile override (options["workload"] overrides config)
        if options is not None and "workload" in options:
            self.active_workload_profile = str(options["workload"])
        else:
            self.active_workload_profile = self.workload_profile

        # Dynamic workload: idle/active values are ASSUMED, not measured
        if self.active_workload_profile == "cyclic":
            low_p = int(self.workload_period_steps[0])
            high_p = int(self.workload_period_steps[1])
            self.current_period = int(self.np_random.integers(low_p, high_p + 1))
            self.current_phase = int(self.np_random.integers(0, self.current_period))
        else:
            self.current_period = 0
            self.current_phase = 0

        if options is not None and "initial_temp" in options:
            self.current_temp = float(options["initial_temp"])
        else:
            # Randomize initial temperature slightly around the target initial temp
            # This helps the RL agent generalize better.
            self.current_temp = float(self.np_random.uniform(self.initial_temp - 5.0, self.initial_temp + 5.0))
        self.dT_dt = 0.0
        self.prev_pump_speed = 0.0
        self.prev_fan_speed = 0.0
        self.current_power_kw = self.base_power_kw
        
        self.total_energy_kwh = 0.0
        self.total_co2_kg = 0.0
        self.total_water_saved = 0.0
        self.timestep = 0
        
        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        """Helper to construct the observation vector."""
        return np.array([
            self.current_temp,
            self.dT_dt,
            self.prev_pump_speed,
            self.prev_fan_speed,
            self.current_power_kw,
            self.emission_factor
        ], dtype=np.float32)

    def set_grid(self, grid_type: str) -> None:
        """
        Live grid switching during operation.
        Changes immediately affect carbon tracking and agent observations.
        
        Args:
            grid_type: Name of the grid (e.g. 'coal', 'india', 'solar', 'wind')
        """
        if grid_type not in self.emission_factors:
            logger.error("Unknown grid: %s", grid_type)
            raise ValueError(f"Unknown grid: {grid_type}")
        self.grid_type = grid_type
        self.emission_factor = self.emission_factors[grid_type]

    def get_sustainability_report(self) -> Dict[str, Any]:
        """
        Generate a simulated Scope 2-style carbon summary report.

        Uses static assumed emission factors for simulation only; this is not
        a certified ISO 14064 inventory or audit report.

        Returns:
            Dictionary containing simulated sustainability metrics.
        """
        return {
            "total_energy_kwh": round(self.total_energy_kwh, 6),
            "total_co2_kg": round(self.total_co2_kg, 6),
            "total_co2_grams": round(self.total_co2_kg * 1000, 4),
            "water_saved_litres": round(self.total_water_saved, 4),
            "grid_type": self.grid_type,
            "emission_factor": self.emission_factor,
            "scope": "Scope 2-style (simulated static grid electricity factor)"
        }
        
    def render(self) -> None:
        """Optional text render for debugging."""
        print(f"Step: {self.timestep} | Temp: {self.current_temp:.2f}°C | dT/dt: {self.dT_dt:.4f} "
              f"| Pump: {self.prev_pump_speed:.2f} | Fan: {self.prev_fan_speed:.2f} "
              f"| Power: {self.current_power_kw:.3f}kW | CO2/kWh: {self.emission_factor}")