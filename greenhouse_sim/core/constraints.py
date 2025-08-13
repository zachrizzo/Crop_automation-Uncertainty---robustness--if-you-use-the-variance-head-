from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class ConstraintsConfig:
    max_rh_pct_late_stage: float = 70.0
    max_co2_ppm: float = 1200.0
    ppfd_max: float = 1200.0
    temp_min_c: float = 15.0
    temp_max_c: float = 35.0


def check_constraints(
    temp_c: float,
    rh_pct: float,
    co2_ppm: float,
    ppfd: float,
    stage_id: int,
    cfg: ConstraintsConfig,
) -> Tuple[bool, List[str], float]:
    violations: List[str] = []
    if temp_c < cfg.temp_min_c:
        violations.append("temp_min")
    if temp_c > cfg.temp_max_c:
        violations.append("temp_max")
    if ppfd > cfg.ppfd_max:
        violations.append("ppfd_max")
    if co2_ppm > cfg.max_co2_ppm:
        violations.append("co2_max")
    if stage_id == 1 and rh_pct > cfg.max_rh_pct_late_stage:
        violations.append("rh_late_stage_max")
    violated = len(violations) > 0
    penalty = -0.1 * len(violations)
    return violated, violations, penalty


