from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import math


@dataclass
class Psychrometrics:
    """Psychrometric utility functions.

    All temperatures in °C. Relative humidity in percent [0,100].
    Returns pressures in kPa.
    """

    @staticmethod
    def saturation_vapor_pressure_kpa(temp_c: float) -> float:
        """Tetens formula: es(T) = 0.6108 * exp(17.27*T/(T+237.3)) [kPa]."""
        return 0.6108 * math.exp(17.27 * temp_c / (temp_c + 237.3))

    @staticmethod
    def actual_vapor_pressure_kpa(temp_c: float, rh_percent: float) -> float:
        es = Psychrometrics.saturation_vapor_pressure_kpa(temp_c)
        return es * max(min(rh_percent, 100.0), 0.0) / 100.0

    @staticmethod
    def vpd_kpa(temp_c: float, rh_percent: float) -> float:
        es = Psychrometrics.saturation_vapor_pressure_kpa(temp_c)
        ea = Psychrometrics.actual_vapor_pressure_kpa(temp_c, rh_percent)
        return max(es - ea, 0.0)


def absolute_humidity_kg_per_m3(temp_c: float, rh_percent: float) -> float:
    """Absolute humidity (kg/m^3) from temperature and RH.

    Uses: AH [g/m^3] = 216.7 * (e[Pa] / T[K]). Convert to kg/m^3.
    """
    t_k = max(temp_c + 273.15, 1.0)
    # Vapor pressure in kPa -> Pa
    e_kpa = Psychrometrics.actual_vapor_pressure_kpa(temp_c, rh_percent)
    e_pa = e_kpa * 1000.0
    ah_g_m3 = 216.7 * (e_pa / t_k)
    return max(ah_g_m3, 0.0) / 1000.0


def rh_from_absolute_humidity(temp_c: float, ah_kg_per_m3: float) -> float:
    """Relative humidity (%) given temperature and absolute humidity (kg/m^3).

    Invert AH relation using saturation vapor pressure at temp.
    """
    t_k = max(temp_c + 273.15, 1.0)
    # From AH formula: e = (AH[g/m^3] * T[K]) / 216.7
    e_pa = (max(ah_kg_per_m3, 0.0) * 1000.0) * (t_k / 216.7)
    e_kpa = e_pa / 1000.0
    es_kpa = Psychrometrics.saturation_vapor_pressure_kpa(temp_c)
    if es_kpa <= 1e-9:
        return 0.0
    rh = 100.0 * (e_kpa / es_kpa)
    return max(0.0, min(100.0, rh))


def convert_solar_wm2_to_ppfd(irradiance_w_m2: float, conversion_factor: float = 2.0) -> float:
    """Approximate conversion from solar irradiance (W/m^2) to PPFD (µmol/m^2/s).

    The factor 2.0 µmol/J is a rough typical value for sunlight.
    """
    return max(irradiance_w_m2, 0.0) * conversion_factor


def lighting_heat_kw(ppfd_umol_m2_s: float, area_m2: float, efficacy_umol_per_j: float) -> float:
    """Compute sensible heat load from electric lighting in kW.

    Q_lights = (PPFD / efficacy_umol_per_J) * area / 1000
    """
    if efficacy_umol_per_j <= 0:
        return 0.0
    watts = (ppfd_umol_m2_s / max(efficacy_umol_per_j, 1e-6)) * area_m2
    return max(watts, 0.0) / 1000.0


def leaf_temperature_c(
    air_temp_c: float,
    ppfd_umol_m2_s: float,
    airflow_m_s: float,
    emissivity: float = 0.96,
) -> float:
    """Very simple leaf energy proxy: hotter under high PPFD, cooler with airflow.

    This is a placeholder for a full energy balance; it nudges VPD realism.
    """
    delta = 0.005 * ppfd_umol_m2_s - 1.5 * airflow_m_s
    return air_temp_c + max(min(delta, 5.0), -5.0)


def temp_update_from_net_heat_kw(
    q_net_kw: float,
    thermal_mass_j_per_c: float,
    dt_seconds: float,
) -> float:
    """Temperature delta (°C) from net sensible heat over dt.

    ΔT = (Q_net * 3600) / thermal_mass
    """
    if thermal_mass_j_per_c <= 0:
        return 0.0
    return (q_net_kw * dt_seconds * 1000.0) / thermal_mass_j_per_c


