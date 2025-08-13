from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass
class GaussianNoise:
    sigma: float
    bias: float = 0.0

    def sample(self) -> float:
        return random.gauss(0.0, self.sigma) + self.bias


@dataclass
class SensorModel:
    noise: GaussianNoise
    dropout_prob: float = 0.0
    stuck_prob: float = 0.0
    _stuck_value: float | None = None

    def measure(self, true_value: float) -> float | None:
        # dropout
        if random.random() < self.dropout_prob:
            return None

        # stuck
        if self._stuck_value is None and random.random() < self.stuck_prob:
            self._stuck_value = true_value
        if self._stuck_value is not None:
            return self._stuck_value

        return true_value + self.noise.sample()


