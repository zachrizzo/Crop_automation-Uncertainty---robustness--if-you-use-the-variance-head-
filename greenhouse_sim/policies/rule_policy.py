from __future__ import annotations

import numpy as np


class RulePolicy:
    def __init__(self, vpd_target_kpa=(0.9, 1.3), dli_target=35.0, co2_day_ppm=1000.0):
        self.vpd_lo, self.vpd_hi = vpd_target_kpa
        self.dli_target = dli_target
        self.co2_day_ppm = co2_day_ppm

    def act(self, obs: np.ndarray) -> np.ndarray:
        temp, rh, vpd, co2, ppfd, *_rest = obs
        d_ppfd = 250.0 if self.vpd_lo <= vpd <= self.vpd_hi else (50.0 if vpd < self.vpd_lo else 0.0)
        if vpd < self.vpd_lo:
            d_temp = 2.0
            d_rh = -4.0
        elif vpd > self.vpd_hi:
            d_temp = -2.0
            d_rh = 4.0
        else:
            d_temp = 0.0
            d_rh = 0.0
        d_co2 = (self.co2_day_ppm - co2) if self.co2_day_ppm > co2 else 0.0
        irrigation = 0.3 if rh < 55 else 0.0
        vent_target = 0.4 if rh > 70 else 0.1
        return np.array([d_ppfd, d_temp, d_rh, d_co2, irrigation, vent_target], dtype=np.float32)


