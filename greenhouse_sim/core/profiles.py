from __future__ import annotations

from dataclasses import dataclass

from .plant import PlantParams


@dataclass
class FacilityProfile:
    area_m2: float
    height_m: float
    thermal_mass_j_per_c: float
    ua_kw_per_c: float
    infiltration_kw_per_c: float
    efficacy_umol_per_j: float
    cooling_kw_max: float
    heating_kw_max: float
    dehum_lph_max: float
    dehum_kwh_per_l: float = 0.0003  # ~0.3 kWh per L
    base_ach: float = 0.2  # background air changes per hour (vents closed)
    ach_full_vent: float = 20.0  # ACH at vent_frac=1.0 (order-of-magnitude for greenhouses)
    humidifier_lph_max: float = 30.0  # optional fogging capacity


@dataclass
class CropProfile:
    name: str
    duration_days: int
    photoperiod_on_h: int
    photoperiod_off_h: int
    plant_params: PlantParams


def cannabis_profile() -> tuple[FacilityProfile, CropProfile]:
    fac = FacilityProfile(
        area_m2=100.0,
        height_m=3.0,
        thermal_mass_j_per_c=5.0e6,
        ua_kw_per_c=0.2,
        infiltration_kw_per_c=0.05,
        efficacy_umol_per_j=2.6,
        cooling_kw_max=30.0,
        heating_kw_max=20.0,
        dehum_lph_max=50.0,
    )
    crop = CropProfile(
        name="cannabis",
        duration_days=56,
        photoperiod_on_h=12,
        photoperiod_off_h=12,
        plant_params=PlantParams(
            g_base_g_m2_h=2.0,
            ppfd_opt=800.0,
            t_opt_c=26.0,
            t_sigma_c=4.0,
            vpd_opt_kpa=1.2,
            vpd_sigma_kpa=0.3,
            co2_k_half_ppm=600.0,
            theta_opt_min=0.4,
            theta_opt_max=0.7,
            disease_rh_threshold=70.0,
            disease_vpd_threshold=0.9,
            disease_alpha=0.01,
            disease_beta=0.02,
            price_per_g=0.05,
        ),
    )
    return fac, crop


def leafy_greens_profile() -> tuple[FacilityProfile, CropProfile]:
    fac = FacilityProfile(
        area_m2=100.0,
        height_m=3.0,
        thermal_mass_j_per_c=5.0e6,
        ua_kw_per_c=0.2,
        infiltration_kw_per_c=0.05,
        efficacy_umol_per_j=2.6,
        cooling_kw_max=30.0,
        heating_kw_max=20.0,
        dehum_lph_max=50.0,
    )
    crop = CropProfile(
        name="leafy_greens",
        duration_days=30,
        photoperiod_on_h=16,
        photoperiod_off_h=8,
        plant_params=PlantParams(
            g_base_g_m2_h=1.2,
            ppfd_opt=400.0,
            t_opt_c=22.0,
            t_sigma_c=3.0,
            vpd_opt_kpa=0.9,
            vpd_sigma_kpa=0.25,
            co2_k_half_ppm=500.0,
            theta_opt_min=0.5,
            theta_opt_max=0.8,
            disease_rh_threshold=75.0,
            disease_vpd_threshold=0.8,
            disease_alpha=0.005,
            disease_beta=0.02,
            price_per_g=0.006,
        ),
    )
    return fac, crop


def tomato_profile() -> tuple[FacilityProfile, CropProfile]:
    fac = FacilityProfile(
        area_m2=200.0,
        height_m=4.5,
        thermal_mass_j_per_c=1.2e7,
        ua_kw_per_c=0.25,
        infiltration_kw_per_c=0.06,
        efficacy_umol_per_j=2.7,
        cooling_kw_max=60.0,
        heating_kw_max=40.0,
        dehum_lph_max=120.0,
    )
    crop = CropProfile(
        name="tomato",
        duration_days=90,
        photoperiod_on_h=16,
        photoperiod_off_h=8,
        plant_params=PlantParams(
            g_base_g_m2_h=1.8,
            ppfd_opt=800.0,
            t_opt_c=25.0,
            t_sigma_c=4.0,
            vpd_opt_kpa=1.1,
            vpd_sigma_kpa=0.3,
            co2_k_half_ppm=600.0,
            theta_opt_min=0.5,
            theta_opt_max=0.8,
            disease_rh_threshold=75.0,
            disease_vpd_threshold=0.8,
            disease_alpha=0.008,
            disease_beta=0.02,
            price_per_g=0.004,
        ),
    )
    return fac, crop


def strawberry_profile() -> tuple[FacilityProfile, CropProfile]:
    fac = FacilityProfile(
        area_m2=150.0,
        height_m=3.5,
        thermal_mass_j_per_c=8.0e6,
        ua_kw_per_c=0.22,
        infiltration_kw_per_c=0.05,
        efficacy_umol_per_j=2.6,
        cooling_kw_max=40.0,
        heating_kw_max=25.0,
        dehum_lph_max=80.0,
    )
    crop = CropProfile(
        name="strawberry",
        duration_days=70,
        photoperiod_on_h=16,
        photoperiod_off_h=8,
        plant_params=PlantParams(
            g_base_g_m2_h=1.4,
            ppfd_opt=600.0,
            t_opt_c=23.0,
            t_sigma_c=3.5,
            vpd_opt_kpa=1.0,
            vpd_sigma_kpa=0.3,
            co2_k_half_ppm=550.0,
            theta_opt_min=0.5,
            theta_opt_max=0.8,
            disease_rh_threshold=75.0,
            disease_vpd_threshold=0.85,
            disease_alpha=0.007,
            disease_beta=0.02,
            price_per_g=0.005,
        ),
    )
    return fac, crop


