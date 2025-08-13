from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List
import csv
from pathlib import Path


def diurnal_sin(hour: int, mean: float, amplitude: float, phase: float = 0.0) -> float:
    r = (hour + phase) / 24.0 * 2 * math.pi
    return mean + amplitude * math.sin(r)


@dataclass
class TOUPricing:
    prices_per_hour: List[float]

    def price(self, hour: int) -> float:
        return float(self.prices_per_hour[hour % 24])


def load_tou_csv(path: str | Path) -> List[float]:
    p = Path(path)
    prices = [0.0] * 24
    with p.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            h = int(row.get("hour", -1))
            price = float(row.get("price", 0.0))
            if 0 <= h < 24:
                prices[h] = price
    # Fill any missing with mean
    if any(pr == 0.0 for pr in prices):
        nonzero = [pr for pr in prices if pr > 0.0]
        mean = sum(nonzero) / len(nonzero) if nonzero else 0.15
        prices = [pr if pr > 0.0 else mean for pr in prices]
    return prices


