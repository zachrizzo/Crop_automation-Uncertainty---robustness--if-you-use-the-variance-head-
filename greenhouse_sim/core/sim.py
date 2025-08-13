from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import math

from .physics import (
    Psychrometrics,
    lighting_heat_kw,
    temp_update_from_net_heat_kw,
    leaf_temperature_c,
    absolute_humidity_kg_per_m3,
    rh_from_absolute_humidity,
    convert_solar_wm2_to_ppfd,
)
from .plant import PlantState, compute_growth, update_disease_risk
from .actuators import LightingState, HVACState, ActuatorLimits, apply_action
from .costs import Pricing, compute_costs
from .constraints import ConstraintsConfig, check_constraints
from .sensors import SensorModel, GaussianNoise
from .utils import diurnal_sin, TOUPricing


@dataclass
class RoomState:
    temp_air_c: float
    rh_pct: float
    co2_ppm: float
    ppfd_umol_m2_s: float
    leaf_temp_c: float
    substrate_theta: float
    substrate_ec: float
    drain_pct: float
    airflow_m_s: float
    dli_mol_m2_day: float
    outside_temp_c: float
    outside_rh_pct: float
    solar_irradiance_w_m2: float


@dataclass
class SimulatorConfig:
    dt_hours: float = 1.0
    internal_substeps: int = 4
    economic_reward: bool = True
    enable_sensors: bool = True
    enable_domain_randomization: bool = True
    tou_prices_per_hour: Optional[list[float]] = None
    reward_mode: str = "economic"  # "economic" or "profit"
    override_outside: bool = False


class GreenhouseSimulator:
    def __init__(
        self,
        facility,
        crop,
        pricing: Pricing,
        limits: ActuatorLimits,
        config: SimulatorConfig | None = None,
    ) -> None:
        self.facility = facility
        self.crop = crop
        self.pricing = pricing
        self.limits = limits
        self.config = config or SimulatorConfig()

        self.area_m2 = facility.area_m2
        self.volume_m3 = facility.area_m2 * facility.height_m

        # States
        self.room = RoomState(
            temp_air_c=24.0,
            rh_pct=60.0,
            co2_ppm=800.0,
            ppfd_umol_m2_s=0.0,
            leaf_temp_c=24.0,
            substrate_theta=0.6,
            substrate_ec=2.0,
            drain_pct=0.0,
            airflow_m_s=0.1,
            dli_mol_m2_day=0.0,
            outside_temp_c=20.0,
            outside_rh_pct=50.0,
            solar_irradiance_w_m2=0.0,
        )
        self.plant = PlantState()
        self.lighting = LightingState()
        self.hvac = HVACState(temp_setpoint_c=24.0, rh_setpoint_pct=60.0)

        self.hour_of_day = 0
        self.day_of_cycle = 0
        self.total_energy_kwh = 0.0
        self.total_co2_kg = 0.0
        self.total_water_m3 = 0.0
        self._step_count = 0
        self._outside_override: dict | None = None

        # Sensors
        self.sensors: dict[str, SensorModel] = {
            "temp_air_C": SensorModel(GaussianNoise(0.2)),
            "rh_pct": SensorModel(GaussianNoise(1.0)),
            "co2_ppm": SensorModel(GaussianNoise(10.0)),
            "ppfd": SensorModel(GaussianNoise(5.0)),
        }

        # Time-of-use pricing schedule
        self.tou = TOUPricing(self.config.tou_prices_per_hour or [
            0.12, 0.12, 0.12, 0.12, 0.12, 0.13, 0.15, 0.18, 0.22, 0.25, 0.27, 0.30,
            0.30, 0.28, 0.26, 0.24, 0.22, 0.20, 0.18, 0.16, 0.14, 0.13, 0.12, 0.12
        ])

        self.constraints_cfg = ConstraintsConfig(
            ppfd_max=self.limits.ppfd_max,
            temp_min_c=self.limits.temp_min_c,
            temp_max_c=self.limits.temp_max_c,
            max_co2_ppm=self.limits.co2_ppm_max,
        )

    def reset(self, seed: Optional[int] = None) -> None:
        import random
        if seed is not None:
            random.seed(seed)
        # Reset states
        self.room.temp_air_c = 24.0
        self.room.rh_pct = 60.0
        self.room.co2_ppm = 800.0
        self.room.ppfd_umol_m2_s = 0.0
        self.room.leaf_temp_c = 24.0
        self.room.substrate_theta = 0.6
        self.room.substrate_ec = 2.0
        self.room.drain_pct = 0.0
        self.room.airflow_m_s = 0.1
        self.room.dli_mol_m2_day = 0.0
        self.room.outside_temp_c = 20.0
        self.room.outside_rh_pct = 50.0
        self.room.solar_irradiance_w_m2 = 0.0
        self.plant = PlantState()
        self.lighting = LightingState()
        self.hvac = HVACState(temp_setpoint_c=24.0, rh_setpoint_pct=60.0)
        self.hour_of_day = 0
        self.day_of_cycle = 0
        self.total_energy_kwh = 0.0
        self.total_co2_kg = 0.0
        self.total_water_m3 = 0.0
        self._step_count = 0

        # Domain randomization: sample multiplicative factors for key params
        if self.config.enable_domain_randomization:
            # Facility
            self.facility.efficacy_umol_per_j *= random.uniform(0.9, 1.1)
            self.facility.ua_kw_per_c *= random.uniform(0.8, 1.2)
            self.facility.infiltration_kw_per_c *= random.uniform(0.8, 1.2)
            # Plant
            pp = self.crop.plant_params
            pp.g_base_g_m2_h *= random.uniform(0.85, 1.15)
            pp.t_opt_c += random.uniform(-0.5, 0.5)
            pp.vpd_opt_kpa += random.uniform(-0.1, 0.1)

    def step(self, action) -> Tuple[Dict, Dict]:
        # Apply action
        act = apply_action(self.lighting, self.hvac, self.limits, action, self.area_m2)
        self.room.ppfd_umol_m2_s = act["ppfd"]

        # Determine lights on/off by photoperiod
        lights_on = (self.hour_of_day % 24) < self.crop.photoperiod_on_h
        if not lights_on:
            self.room.ppfd_umol_m2_s = 0.0

        dt_s = self.config.dt_hours * 3600 / self.config.internal_substeps

        energy_kwh = 0.0
        water_m3 = 0.0
        co2_kg = 0.0
        irrigation_l_total = 0.0
        dehum_l_total = 0.0

        for _ in range(self.config.internal_substeps):
            # Outside environment: either override or synthetic diurnal
            if self.config.override_outside and self._outside_override is not None:
                self.room.outside_temp_c = float(self._outside_override.get("outside_temp_C", self.room.outside_temp_c))
                self.room.outside_rh_pct = float(self._outside_override.get("outside_rh_pct", self.room.outside_rh_pct))
                self.room.solar_irradiance_w_m2 = float(self._outside_override.get("solar_irradiance_W_m2", self.room.solar_irradiance_w_m2))
            else:
                self.room.outside_temp_c = diurnal_sin(self.hour_of_day, mean=18.0, amplitude=6.0, phase=6.0)
                self.room.outside_rh_pct = max(30.0, min(90.0, 60.0 - 10.0 * math.sin((self.hour_of_day / 24.0) * 2 * math.pi)))
                # Keep natural solar only when photoperiod lights are on (legacy behavior for baseline tests)
                self.room.solar_irradiance_w_m2 = max(0.0, 600.0 * math.sin(((self.hour_of_day - 6) / 24.0) * math.pi)) if lights_on else 0.0

            # Vent lag: first-order towards target
            self.hvac.vent_frac += 0.2 * (self.hvac.vent_target_frac - self.hvac.vent_frac)
            self.hvac.vent_frac = max(0.0, min(1.0, self.hvac.vent_frac))

            # Heat balance and HVAC control (feedforward + proportional)
            q_lights_kw = lighting_heat_kw(
                self.room.ppfd_umol_m2_s, self.area_m2, self.facility.efficacy_umol_per_j
            )
            # Transmission and infiltration
            delta_t = self.room.outside_temp_c - self.room.temp_air_c
            q_trans_kw = self.facility.ua_kw_per_c * delta_t
            # Infiltration carries sensible + latent; approximate sensible only here
            q_infil_kw = self.facility.infiltration_kw_per_c * (1.0 + 1.0 * self.hvac.vent_frac) * delta_t

            # Proportional around setpoint with lights feedforward
            temp_error_air = self.room.temp_air_c - self.hvac.temp_setpoint_c
            cool_demand_kw = max(0.0, q_lights_kw + 2.0 * temp_error_air)
            heat_demand_kw = max(0.0, -2.0 * temp_error_air)
            self.hvac.cooling_kw = min(self.limits.cooling_kw_max, cool_demand_kw)
            self.hvac.heating_kw = min(self.limits.heating_kw_max, heat_demand_kw)

            q_net_kw = q_lights_kw + q_trans_kw + q_infil_kw - self.hvac.cooling_kw + self.hvac.heating_kw
            dT = temp_update_from_net_heat_kw(q_net_kw, self.facility.thermal_mass_j_per_c, dt_s)
            self.room.temp_air_c += dT

            # Humidity mass balance (absolute humidity, kg/m^3)
            # State to absolute humidity
            ah_room = absolute_humidity_kg_per_m3(self.room.temp_air_c, self.room.rh_pct)
            ah_out = absolute_humidity_kg_per_m3(self.room.outside_temp_c, self.room.outside_rh_pct)
            volume_m3 = self.volume_m3
            # Air exchange via ventilation: ACH baseline + vent-driven
            ach = self.facility.base_ach + self.facility.ach_full_vent * max(self.hvac.vent_frac, 0.0)
            # Moisture removal via dehumidifier (convert L/h to kg/s): 1 L ~ 1 kg
            rh_error = self.hvac.rh_setpoint_pct - self.room.rh_pct
            dehum_lph = 0.0
            humid_lph = 0.0
            if rh_error < 0:
                dehum_lph = min(self.limits.dehum_lph_max, -rh_error)
            elif rh_error > 0 and hasattr(self.facility, "humidifier_lph_max"):
                humid_lph = min(self.facility.humidifier_lph_max, rh_error)
            dehum_kg_s = max(dehum_lph, 0.0) / 3600.0
            humid_kg_s = max(humid_lph, 0.0) / 3600.0
            # Moisture from plant transpiration (kg/s)
            vpd = Psychrometrics.vpd_kpa(self.room.temp_air_c, self.room.rh_pct)
            # Transpiration scales with PPFD, biomass, and VPD (bounded)
            transp_lph = max(0.0, 0.002 * self.plant.biomass_g_m2 * (self.room.ppfd_umol_m2_s / 800.0) * min(max(vpd / 1.2, 0.3), 2.0))
            transp_kg_s = transp_lph / 3600.0
            # Air exchange term drives AH toward outside
            d_ah_dt_vent = ach * (ah_out - ah_room) / 3600.0
            # Dehumidifier removes moisture uniformly from air mass
            # Convert kg/s to kg/m^3/s by dividing by volume
            d_ah_dt_dehum = -dehum_kg_s / max(volume_m3, 1e-6)
            d_ah_dt_humid = humid_kg_s / max(volume_m3, 1e-6)
            # Transpiration adds moisture to room air
            d_ah_dt_transp = transp_kg_s / max(volume_m3, 1e-6)
            ah_room += (d_ah_dt_vent + d_ah_dt_dehum + d_ah_dt_humid + d_ah_dt_transp) * dt_s
            # Update RH from AH and temperature
            self.room.rh_pct = rh_from_absolute_humidity(self.room.temp_air_c, max(ah_room, 0.0))

            # CO2 dynamics: mass balance with ventilation, injection, and plant uptake
            co2_outside_ppm = 420.0
            # Convert ppm to fraction for mixing
            co2_room_frac = max(self.room.co2_ppm, 0.0) * 1e-6
            co2_out_frac = co2_outside_ppm * 1e-6
            # Ventilation mixing term on fraction
            d_co2_frac_dt_vent = ach * (co2_out_frac - co2_room_frac) / 3600.0
            # Plant uptake (photosynthesis) heuristic: scales with PPFD, biomass, and VPD; disabled lights off
            uptake_frac_per_s = 0.0
            if lights_on:
                uptake_frac_per_s = min(
                    2e-6,
                    8e-9 * (self.room.ppfd_umol_m2_s / 800.0) * max(self.plant.biomass_g_m2, 0.0) * min(max(vpd / 1.2, 0.7), 1.3),
                )
            d_co2_frac_dt_uptake = -uptake_frac_per_s
            # Injection: add toward setpoint when allowed
            co2_lockout = self.hvac.vent_frac >= 0.2
            d_co2_frac_dt_inject = 0.0
            if lights_on and act["co2_sp"] > 0 and not co2_lockout:
                target_frac = min(act["co2_sp"], self.limits.co2_ppm_max) * 1e-6
                # simple first-order approach toward target
                d_co2_frac_dt_inject = max(0.0, (target_frac - co2_room_frac)) * 0.2 / 3600.0
                # Account injected mass cost (approximate): convert delta ppm to kg via room volume
                inject_ppm_equiv = max(0.0, (target_frac - co2_room_frac)) * 1e6 * (dt_s * 0.2 / 3600.0)
                co2_kg += inject_ppm_equiv * 1e-6 * self.volume_m3 * 1.842e-3
            co2_room_frac += (d_co2_frac_dt_vent + d_co2_frac_dt_uptake + d_co2_frac_dt_inject) * dt_s
            self.room.co2_ppm = max(0.0, co2_room_frac) * 1e6

            # Substrate moisture & transpiration coupling
            irrigation_l = act["irrigation_lph"] * (dt_s / 3600.0)
            # Transpiration ~ ppfd * biomass factor * vpd effect
            transp_lph = max(0.0, 0.002 * self.plant.biomass_g_m2 * (self.room.ppfd_umol_m2_s / 800.0))
            uptake_l = transp_lph * (dt_s / 3600.0)
            net_l = irrigation_l - uptake_l
            self.room.substrate_theta = max(0.0, min(1.0, self.room.substrate_theta + 0.001 * net_l))
            self.room.drain_pct = max(0.0, self.room.substrate_theta - 0.8) * 100.0
            irrigation_l_total += irrigation_l

            # Energy consumption
            energy_kwh += (
                max(q_lights_kw, 0.0) * (dt_s / 3600.0)
                + self.hvac.cooling_kw * (dt_s / 3600.0)
                + self.hvac.heating_kw * (dt_s / 3600.0)
                + max(dehum_lph, 0.0) * (dt_s / 3600.0) * self.facility.dehum_kwh_per_l
            )
            dehum_l_total += max(dehum_lph, 0.0) * (dt_s / 3600.0)

            # DLI accumulation when lights on
            self.room.dli_mol_m2_day += self.room.ppfd_umol_m2_s * dt_s / 1e6

        # Plant update
        # Leaf energy balance for better VPD
        self.room.leaf_temp_c = leaf_temperature_c(self.room.temp_air_c, self.room.ppfd_umol_m2_s, self.room.airflow_m_s)
        vpd = Psychrometrics.vpd_kpa(self.room.leaf_temp_c, self.room.rh_pct)
        # Stage update (simple: first half veg, second half flower)
        self.plant.stage_id = 1 if self.day_of_cycle >= max(1, int(self.crop.duration_days * 0.5)) else 0
        growth, new_quality = compute_growth(
            self.plant,
            self.crop.plant_params,
            self.room.ppfd_umol_m2_s,
            self.room.temp_air_c,
            vpd,
            self.room.co2_ppm,
            self.room.substrate_theta,
            stage_multiplier=1.0 if self.plant.stage_id == 1 else 0.8,
        )
        self.plant.biomass_g_m2 += growth * self.config.dt_hours
        self.plant.quality_idx = new_quality
        self.plant.disease_risk = update_disease_risk(
            self.plant.disease_risk,
            self.room.rh_pct,
            vpd,
            self.crop.plant_params.disease_alpha,
            self.crop.plant_params.disease_beta,
            self.crop.plant_params.disease_rh_threshold,
            self.crop.plant_params.disease_vpd_threshold,
        )

        # Costs and reward
        energy_price = self.tou.price(self.hour_of_day)
        # Water cost from irrigation; dehumidified water is not charged
        water_m3 = irrigation_l_total / 1000.0
        total_cost, energy_cost, co2_cost, water_cost = compute_costs(
            energy_kwh, co2_kg, water_m3, Pricing(energy_price_per_kwh=energy_price, co2_price_per_kg=self.pricing.co2_price_per_kg, water_price_per_m3=self.pricing.water_price_per_m3)
        )
        self.total_energy_kwh += energy_kwh
        self.total_co2_kg += co2_kg
        self.total_water_m3 += water_m3

        violated, which, constraint_penalty = check_constraints(
            self.room.temp_air_c,
            self.room.rh_pct,
            self.room.co2_ppm,
            self.room.ppfd_umol_m2_s,
            self.plant.stage_id,
            self.constraints_cfg,
        )
        # Rewards
        revenue_delta = growth * self.config.dt_hours * self.crop.plant_params.price_per_g
        shaping_reward = revenue_delta - total_cost + constraint_penalty
        reward = -total_cost if self.config.reward_mode == "economic" else shaping_reward

        true_state = {
            "temp_air_C": self.room.temp_air_c,
            "rh_pct": self.room.rh_pct,
            "vpd_kpa": vpd,
            "co2_ppm": self.room.co2_ppm,
            "ppfd": self.room.ppfd_umol_m2_s,
            "leaf_temp_C": self.room.leaf_temp_c,
            "substrate_moisture_frac": self.room.substrate_theta,
            "substrate_ec": self.room.substrate_ec,
            "drain_pct": self.room.drain_pct,
            "airflow_m_s": self.room.airflow_m_s,
            "outside_temp_C": self.room.outside_temp_c,
            "outside_rh_pct": self.room.outside_rh_pct,
            "solar_irradiance_W_m2": self.room.solar_irradiance_w_m2,
            "hour_of_day": self.hour_of_day,
            "day_of_cycle": self.day_of_cycle,
            "stage_id": self.plant.stage_id,
            "biomass_g_m2": self.plant.biomass_g_m2,
            "quality_idx": self.plant.quality_idx,
            "disease_risk": self.plant.disease_risk,
            "vent_frac": self.hvac.vent_frac,
        }
        meas_state = self._measure(true_state) if self.config.enable_sensors else true_state

        info = {
            "costs": {
                "energy_kwh": energy_kwh,
                "energy_$": energy_cost,
                "co2_kg": co2_kg,
                "co2_$": co2_cost,
                "water_m3": water_m3,
                "water_$": water_cost,
                "total_$": total_cost,
            },
            "features": {
                "DLI": self.room.dli_mol_m2_day,
                "irrigation_l": irrigation_l_total,
                "dehum_l": dehum_l_total,
            },
            "reward_components": {
                "shaping": shaping_reward,
            },
            "constraints": {"violated": violated, "which": which},
            "state_true": true_state,
            "state_meas": meas_state,
        }

        # Advance time
        self.hour_of_day = (self.hour_of_day + int(self.config.dt_hours)) % 24
        if self.hour_of_day == 0:
            self.day_of_cycle += 1
            self.room.dli_mol_m2_day = 0.0
        self._step_count += 1

        # Terminal harvest profit bonus
        terminated = self.day_of_cycle >= self.crop.duration_days
        if terminated and self.config.reward_mode == "profit":
            disease_penalty = min(max(self.plant.disease_risk * 0.5, 0.0), 1.0)
            terminal_revenue = self.plant.biomass_g_m2 * self.crop.plant_params.price_per_g * (1.0 - disease_penalty)
            reward += terminal_revenue
            info.setdefault("reward_components", {})["terminal_profit"] = terminal_revenue

        # Expose the actual reward used this step for downstream consumers (Env, loggers)
        info["reward"] = float(reward)
        return meas_state, info

    def set_outside(self, outside: Dict[str, float]) -> None:
        """Override outside conditions when config.override_outside=True.

        Expected keys: "outside_temp_C", "outside_rh_pct", "solar_irradiance_W_m2".
        """
        self._outside_override = dict(outside)

    def _measure(self, state: Dict) -> Dict:
        measured = state.copy()
        for k, sensor in self.sensors.items():
            if k in measured:
                val = measured[k]
                m = sensor.measure(float(val))
                measured[k] = float(val if m is None else m)
        return measured

    def get_obs_dict(self) -> Dict:
        vpd = Psychrometrics.vpd_kpa(self.room.temp_air_c, self.room.rh_pct)
        state = {
            "temp_air_C": self.room.temp_air_c,
            "rh_pct": self.room.rh_pct,
            "vpd_kpa": vpd,
            "co2_ppm": self.room.co2_ppm,
            "ppfd": self.room.ppfd_umol_m2_s,
            "leaf_temp_C": self.room.leaf_temp_c,
            "substrate_moisture_frac": self.room.substrate_theta,
            "substrate_ec": self.room.substrate_ec,
            "drain_pct": self.room.drain_pct,
            "airflow_m_s": self.room.airflow_m_s,
            "outside_temp_C": self.room.outside_temp_c,
            "outside_rh_pct": self.room.outside_rh_pct,
            "solar_irradiance_W_m2": self.room.solar_irradiance_w_m2,
            "hour_of_day": self.hour_of_day,
            "day_of_cycle": self.day_of_cycle,
            "stage_id": self.plant.stage_id,
            "biomass_g_m2": self.plant.biomass_g_m2,
            "quality_idx": self.plant.quality_idx,
            "disease_risk": self.plant.disease_risk,
        }
        return self._measure(state) if self.config.enable_sensors else state


