from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from greenhouse_sim.core.env import GreenhouseEnv
from greenhouse_sim.core.profiles import (
    cannabis_profile,
    leafy_greens_profile,
    tomato_profile,
    strawberry_profile,
)
from greenhouse_sim.core.sim import SimulatorConfig
from greenhouse_sim.core.calibration import least_squares_fit


def _select_profile(name: str):
    name = (name or "cannabis").lower()
    if name == "leafy_greens":
        return leafy_greens_profile()
    if name == "tomato":
        return tomato_profile()
    if name == "strawberry":
        return strawberry_profile()
    return cannabis_profile()


def _build_env(profile: str, dt_hours: float = 1.0) -> GreenhouseEnv:
    facility, crop = _select_profile(profile)
    cfg = SimulatorConfig(dt_hours=dt_hours, reward_mode="economic")
    # Domain randomization must be off for calibration
    cfg.enable_domain_randomization = False
    # Allow outside override from data
    cfg.override_outside = True
    from greenhouse_sim.core.actuators import ActuatorLimits
    from greenhouse_sim.core.costs import Pricing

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
    env = GreenhouseEnv(facility, crop, pricing, limits, dt_hours=dt_hours, economic_reward=True)
    # propagate config
    env.sim.config = cfg
    return env


def calibrate_from_logs(
    csv_path: str,
    profile: str = "cannabis",
    dt_hours: float = 1.0,
    fit_params: List[str] | None = None,
    steps: int | None = None,
    ignore_co2: bool = False,
) -> Dict[str, float]:
    df = pd.read_csv(csv_path)
    if steps is None:
        steps = len(df)
    steps = int(min(steps, len(df)))

    # Required columns
    required = [
        "outside_temp_C",
        "outside_rh_pct",
        "solar_irradiance_W_m2",
        "inside_temp_C",
        "inside_rh_pct",
    ]
    if not ignore_co2:
        required.append("inside_co2_ppm")
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    env = _build_env(profile=profile, dt_hours=dt_hours)
    env.reset(seed=0)

    # Parameter vector to fit
    facility = env.sim.facility
    names = fit_params or [
        "ua_kw_per_c",
        "infiltration_kw_per_c",
        "thermal_mass_j_per_c",
        "base_ach",
        "ach_full_vent",
    ]
    initial = np.array([
        facility.ua_kw_per_c,
        facility.infiltration_kw_per_c,
        facility.thermal_mass_j_per_c,
        getattr(facility, "base_ach", 0.2),
        getattr(facility, "ach_full_vent", 20.0),
    ], dtype=float)[: len(names)]

    def simulate_fn(params: np.ndarray) -> np.ndarray:
        # Update facility params
        for name, value in zip(names, params):
            setattr(env.sim.facility, name, float(value))
        # Run simulation replay with outside overrides and no-op actions unless provided
        obs_list = []
        env.sim.reset(seed=0)
        env.sim.config.override_outside = True
        for i in range(steps):
            row = df.iloc[i]
            env.sim.set_outside(
                {
                    "outside_temp_C": float(row["outside_temp_C"]),
                    "outside_rh_pct": float(row["outside_rh_pct"]),
                    "solar_irradiance_W_m2": float(row["solar_irradiance_W_m2"]),
                }
            )
            # Optional columns for controls
            action = env.action_space.sample() * 0.0
            for j, key in enumerate(["d_ppfd", "d_temp", "d_rh", "d_co2", "irrigation_frac", "vent_target"]):
                col = f"action_{key}"
                if col in df.columns:
                    action[j] = float(row[col])
            obs, reward, terminated, truncated, info = env.step(action)
            # Collect simulated inside measures
            row_vals = [
                info["state_true"]["temp_air_C"],
                info["state_true"]["rh_pct"],
            ]
            if not ignore_co2:
                row_vals.append(info["state_true"]["co2_ppm"])
            obs_list.append(row_vals)
            if terminated or truncated:
                break
        arr = np.array(obs_list, dtype=float)
        return arr.reshape(-1)

    target_cols = ["inside_temp_C", "inside_rh_pct"]
    if not ignore_co2 and "inside_co2_ppm" in df.columns:
        target_cols.append("inside_co2_ppm")
    target = df[target_cols].iloc[:steps].to_numpy(dtype=float).reshape(-1)
    result = least_squares_fit(names, initial, simulate_fn, target, max_iter=50, lr=0.05)
    return result.params


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate simulator facility parameters from logs")
    p.add_argument("csv", help="CSV with columns: outside_temp_C,outside_rh_pct,solar_irradiance_W_m2,inside_temp_C,inside_rh_pct,inside_co2_ppm, optional action_* columns")
    p.add_argument("--profile", default="cannabis", help="Profile to use: cannabis|leafy_greens|tomato|strawberry")
    p.add_argument("--dt", type=float, default=1.0, help="Timestep hours")
    p.add_argument("--steps", type=int, default=None, help="Number of steps to use")
    p.add_argument("--ignore_co2", action="store_true", help="Fit only temp/RH if CO2 missing or sparse")
    args = p.parse_args()
    params = calibrate_from_logs(args.csv, profile=args.profile, dt_hours=args.dt, steps=args.steps, ignore_co2=args.ignore_co2)
    for k, v in params.items():
        print(f"{k}={v}")


if __name__ == "__main__":
    main()


