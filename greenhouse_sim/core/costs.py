from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Pricing:
    energy_price_per_kwh: float
    co2_price_per_kg: float
    water_price_per_m3: float


def compute_costs(
    energy_kwh: float,
    co2_kg: float,
    water_m3: float,
    pricing: Pricing,
) -> tuple[float, float, float, float]:
    energy_cost = max(energy_kwh, 0.0) * pricing.energy_price_per_kwh
    co2_cost = max(co2_kg, 0.0) * pricing.co2_price_per_kg
    water_cost = max(water_m3, 0.0) * pricing.water_price_per_m3
    total = energy_cost + co2_cost + water_cost
    return total, energy_cost, co2_cost, water_cost


