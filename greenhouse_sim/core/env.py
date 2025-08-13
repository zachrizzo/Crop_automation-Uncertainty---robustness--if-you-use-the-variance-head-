from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple, Optional, List
import gymnasium as gym
import numpy as np
import yaml

from .profiles import cannabis_profile, leafy_greens_profile, tomato_profile, strawberry_profile, FacilityProfile, CropProfile
from .sim import GreenhouseSimulator, SimulatorConfig
from .actuators import ActuatorLimits
from .costs import Pricing


class GreenhouseEnv(gym.Env):
    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        facility: FacilityProfile,
        crop: CropProfile,
        pricing: Pricing,
        limits: ActuatorLimits,
        dt_hours: float = 1.0,
        economic_reward: bool = True,
        obs_keys: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self.economic_reward = economic_reward
        self.sim = GreenhouseSimulator(
            facility=facility,
            crop=crop,
            pricing=pricing,
            limits=limits,
            config=SimulatorConfig(dt_hours=dt_hours, reward_mode=("economic" if economic_reward else "profit")),
        )

        # Action: [d_ppfd, d_temp, d_rh, d_co2, irrigation_frac, vent_target]
        self.action_space = gym.spaces.Box(
            low=np.array([-300.0, -3.0, -8.0, -300.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([300.0, 3.0, 8.0, 300.0, 1.0, 1.0], dtype=np.float32),
        )

        # Observation space; allow masking later
        self.all_obs_keys = [
            "temp_air_C","rh_pct","vpd_kpa","co2_ppm","ppfd","leaf_temp_C",
            "substrate_moisture_frac","substrate_ec","drain_pct","airflow_m_s",
            "outside_temp_C","outside_rh_pct","solar_irradiance_W_m2",
            "hour_of_day","day_of_cycle","stage_id","biomass_g_m2","quality_idx","disease_risk","vent_frac"
        ]
        self.obs_keys = obs_keys or self.all_obs_keys
        high = np.array([
            60.0,  # temp
            100.0,  # rh
            5.0,  # vpd
            5000.0,  # co2
            limits.ppfd_max,  # ppfd
            60.0,  # leaf temp
            1.0,  # theta
            10.0,  # ec
            100.0,  # drain
            5.0,  # airflow
            60.0,  # outside temp
            100.0,  # outside rh
            1200.0,  # solar
            23.0,  # hour
            1000.0,  # day of cycle
            3.0,  # stage id
            10000.0,  # biomass
            1.0,  # quality
            1.0,  # disease
            1.0,  # vent_frac
        ], dtype=np.float32)
        low = np.zeros_like(high)
        # Build index map
        self._obs_index = {k: i for i, k in enumerate(self.all_obs_keys)}
        # Construct masks
        mask_idx = [self._obs_index[k] for k in self.obs_keys]
        self._mask_idx = mask_idx
        self.observation_space = gym.spaces.Box(low=low[mask_idx], high=high[mask_idx])

        self.terminated = False
        self.truncated = False

    @staticmethod
    def from_yaml(config_path: str) -> "GreenhouseEnv":
        # Load minimal YAML with optional obs_keys and tou csv
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f) or {}
        profile = cfg.get("profile", "cannabis")
        if profile == "leafy_greens":
            facility, crop = leafy_greens_profile()
        elif profile == "tomato":
            facility, crop = tomato_profile()
        elif profile == "strawberry":
            facility, crop = strawberry_profile()
        else:
            facility, crop = cannabis_profile()
        limits = ActuatorLimits(
            ppfd_min=0.0,
            ppfd_max=1200.0,
            temp_min_c=15.0,
            temp_max_c=35.0,
            rh_min_pct=30.0,
            rh_max_pct=90.0,
            cooling_kw_max=facility.cooling_kw_max,
            heating_kw_max=facility.heating_kw_max,
            dehum_lph_max=facility.dehum_lph_max,
            irrigation_lph_per_100m2_max=150.0,
            co2_ppm_min=0.0,
            co2_ppm_max=1200.0,
            vent_frac_min=0.0,
            vent_frac_max=1.0,
        )
        pricing = Pricing(energy_price_per_kwh=0.15, co2_price_per_kg=0.2, water_price_per_m3=1.0)
        dt = float(cfg.get("dt_hours", 1.0))
        econ = bool(cfg.get("economic_reward", True))
        obs_keys = cfg.get("obs_keys")
        return GreenhouseEnv(facility, crop, pricing, limits, dt_hours=dt, economic_reward=econ, obs_keys=obs_keys)

    def seed(self, seed: int | None = None) -> None:
        gym.utils.seeding.np_random(seed)

    def reset(self, seed: int | None = None, options: Dict | None = None):
        super().reset(seed=seed)
        self.terminated = False
        self.truncated = False
        self.sim.reset(seed=seed)
        obs, _ = self._get_obs(self.sim.get_obs_dict())
        info = {
            "profile": self.sim.crop.name,
            "pricing": {
                "energy": self.sim.pricing.energy_price_per_kwh,
                "co2": self.sim.pricing.co2_price_per_kg,
                "water": self.sim.pricing.water_price_per_m3,
            },
        }
        return obs, info

    def step(self, action: np.ndarray):
        if self.terminated or self.truncated:
            raise RuntimeError("Episode finished. Call reset().")

        action = np.asarray(action, dtype=np.float32)
        obs_dict, info = self.sim.step(action)
        obs, _ = self._get_obs(obs_dict)

        # Termination: end of crop duration
        self.terminated = self.sim.day_of_cycle >= self.sim.crop.duration_days
        # Use simulator-provided reward when in profit mode; otherwise economic cost minimization
        reward = float(info.get("reward")) if not self.economic_reward else float(-info["costs"]["total_$"])
        return obs, reward, self.terminated, self.truncated, info

    def _get_obs(self, obs_dict: Dict | None = None):
        if obs_dict is None:
            obs_dict = self.sim.get_obs_dict()
        full = [
            obs_dict["temp_air_C"],
            obs_dict["rh_pct"],
            obs_dict["vpd_kpa"],
            obs_dict["co2_ppm"],
            obs_dict["ppfd"],
            obs_dict["leaf_temp_C"],
            obs_dict["substrate_moisture_frac"],
            obs_dict["substrate_ec"],
            obs_dict["drain_pct"],
            obs_dict["airflow_m_s"],
            obs_dict["outside_temp_C"],
            obs_dict["outside_rh_pct"],
            obs_dict["solar_irradiance_W_m2"],
            float(obs_dict["hour_of_day"]),
            float(obs_dict["day_of_cycle"]),
            float(obs_dict["stage_id"]),
            obs_dict["biomass_g_m2"],
            obs_dict["quality_idx"],
            obs_dict["disease_risk"],
            obs_dict.get("vent_frac", 0.0),
        ]
        obs = np.array([full[i] for i in self._mask_idx], dtype=np.float32)
        return obs, {}


