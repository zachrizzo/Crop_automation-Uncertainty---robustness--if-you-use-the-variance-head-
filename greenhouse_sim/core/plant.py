from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class PlantState:
    biomass_g_m2: float = 50.0
    quality_idx: float = 0.9
    disease_risk: float = 0.05
    stage_id: int = 0  # 0=veg,1=flower or crop-specific


@dataclass
class PlantParams:
    g_base_g_m2_h: float
    ppfd_opt: float
    t_opt_c: float
    t_sigma_c: float
    vpd_opt_kpa: float
    vpd_sigma_kpa: float
    co2_k_half_ppm: float
    theta_opt_min: float
    theta_opt_max: float
    disease_rh_threshold: float
    disease_vpd_threshold: float
    disease_alpha: float
    disease_beta: float
    price_per_g: float


def gaussian_response(x: float, mu: float, sigma: float) -> float:
    if sigma <= 0:
        return 0.0
    return math.exp(-0.5 * ((x - mu) / sigma) ** 2)


def rectangular_hyperbola(x: float, k: float) -> float:
    # y = x/(x+k) with k>0
    return x / (x + max(k, 1e-6)) if x > 0 else 0.0


def compute_growth(
    plant: PlantState,
    params: PlantParams,
    ppfd: float,
    temp_c: float,
    vpd_kpa: float,
    co2_ppm: float,
    theta: float,
    stage_multiplier: float,
) -> tuple[float, float]:
    """Return (delta_biomass_g_m2, new_quality).

    Quality increases with stability and decreases with stress proxy via disease risk.
    """
    f_light = rectangular_hyperbola(ppfd, params.ppfd_opt)
    f_temp = gaussian_response(temp_c, params.t_opt_c, params.t_sigma_c)
    f_vpd = gaussian_response(vpd_kpa, params.vpd_opt_kpa, params.vpd_sigma_kpa)
    f_co2 = rectangular_hyperbola(co2_ppm, params.co2_k_half_ppm)
    f_water = 1.0 if params.theta_opt_min <= theta <= params.theta_opt_max else 0.6

    growth = (
        params.g_base_g_m2_h
        * f_light
        * f_temp
        * f_vpd
        * f_co2
        * f_water
        * max(stage_multiplier, 0.0)
        * (1.0 - min(max(plant.disease_risk, 0.0), 1.0) * 0.5)
    )

    # Quality heuristic
    quality = plant.quality_idx
    stability_score = 0.5 * (f_temp + f_vpd)
    stress = 1.0 - min(f_water, 1.0)
    quality = max(0.0, min(1.0, quality + 0.01 * stability_score - 0.01 * stress - 0.02 * plant.disease_risk))

    return growth, quality


def update_disease_risk(
    disease_risk: float,
    rh_percent: float,
    vpd_kpa: float,
    alpha: float,
    beta: float,
    rh_threshold: float,
    vpd_threshold: float,
) -> float:
    risk = disease_risk
    if rh_percent > rh_threshold or vpd_kpa < vpd_threshold:
        risk += alpha
    else:
        risk -= beta
    return max(0.0, min(1.0, risk))


