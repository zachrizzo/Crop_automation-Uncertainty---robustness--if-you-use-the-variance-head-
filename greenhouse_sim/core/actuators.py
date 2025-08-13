from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LightingState:
    ppfd_umol_m2_s: float = 0.0


@dataclass
class HVACState:
    temp_setpoint_c: float
    rh_setpoint_pct: float
    cooling_kw: float = 0.0
    heating_kw: float = 0.0
    dehum_lph: float = 0.0
    vent_target_frac: float = 0.0  # desired 0..1
    vent_frac: float = 0.0         # actual 0..1 (lagged)


@dataclass
class ActuatorLimits:
    ppfd_min: float
    ppfd_max: float
    temp_min_c: float
    temp_max_c: float
    rh_min_pct: float
    rh_max_pct: float
    cooling_kw_max: float
    heating_kw_max: float
    dehum_lph_max: float
    irrigation_lph_per_100m2_max: float
    co2_ppm_min: float
    co2_ppm_max: float
    vent_frac_min: float = 0.0
    vent_frac_max: float = 1.0


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def apply_action(
    lighting: LightingState,
    hvac: HVACState,
    limits: ActuatorLimits,
    action,
    area_m2: float,
) -> dict:
    """Apply continuous actions with clamping.

    action = [d_ppfd, d_temp, d_rh, d_co2, irrigation_rate_0_1]
    """
    # Support both 5-dim and 6-dim actions; last element optional vent target
    d_ppfd, d_temp, d_rh, d_co2, irrigation_frac = action[:5]
    vent_target = action[5] if len(action) >= 6 else hvac.vent_target_frac

    lighting.ppfd_umol_m2_s = clamp(
        lighting.ppfd_umol_m2_s + d_ppfd, limits.ppfd_min, limits.ppfd_max
    )

    hvac.temp_setpoint_c = clamp(
        hvac.temp_setpoint_c + d_temp, limits.temp_min_c, limits.temp_max_c
    )
    hvac.rh_setpoint_pct = clamp(
        hvac.rh_setpoint_pct + d_rh, limits.rh_min_pct, limits.rh_max_pct
    )

    irrigation_lph = clamp(irrigation_frac, 0.0, 1.0) * (
        limits.irrigation_lph_per_100m2_max * (area_m2 / 100.0)
    )

    # Vent target (absolute)
    hvac.vent_target_frac = clamp(float(vent_target), limits.vent_frac_min, limits.vent_frac_max)

    # Cooling/Heating simplistic controller towards setpoints will be handled in sim loop

    return {
        "ppfd": lighting.ppfd_umol_m2_s,
        "temp_sp": hvac.temp_setpoint_c,
        "rh_sp": hvac.rh_setpoint_pct,
        "irrigation_lph": irrigation_lph,
        "co2_sp": clamp(d_co2, limits.co2_ppm_min, limits.co2_ppm_max),
        "vent_target_frac": hvac.vent_target_frac,
    }


