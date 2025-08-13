from __future__ import annotations

import numpy as np


class RulePolicy:
    """Simple heuristic controller to keep temp/RH/CO2 reasonable.

    Outputs action: [d_ppfd, d_temp, d_rh, d_co2, irrigation_frac, vent_target]
    """

    def __init__(self) -> None:
        self._last_action = np.zeros(6, dtype=np.float32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        # Index hints (may be masked): temp, rh, vpd, co2, ppfd
        temp = float(obs[0])
        rh = float(obs[1])
        vpd = float(obs[2])
        co2 = float(obs[3])
        ppfd = float(obs[4])
        # Aim for temp 25-26C, RH 55-60%, CO2 ~900 ppm, PPFD ~600-800
        d_temp = -1.0 if temp > 26.0 else (1.0 if temp < 24.0 else 0.0)
        # steer RH
        d_rh = -4.0 if rh > 65.0 else (4.0 if rh < 50.0 else 0.0)
        # CO2 adjust
        d_co2 = 150.0 if co2 < 850.0 else (-150.0 if co2 > 1000.0 else 0.0)
        # PPFD gentle towards 700
        d_ppfd = 100.0 if ppfd < 650.0 else (-100.0 if ppfd > 800.0 else 0.0)
        # Irrigation light, bump if very low substrate moisture if present else nominal
        irrigation_frac = 0.15
        # Vent target to help VPD into 1.0-1.3 (invert correctly)
        if vpd < 0.9:
            # too humid -> dehumidify, raise temp a bit
            vent_target = 0.6
            d_rh = -6.0
            d_temp = max(d_temp, 0.5)
        elif vpd > 1.4:
            # too dry -> retain moisture, humidify, lower temp a bit
            vent_target = 0.1
            d_rh = 6.0
            d_temp = min(d_temp, -0.5)
        else:
            vent_target = 0.3
        action = np.array([d_ppfd, d_temp, d_rh, d_co2, irrigation_frac, vent_target], dtype=np.float32)
        self._last_action = action
        return action


