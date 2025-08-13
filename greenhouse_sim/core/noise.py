from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass
class OrnsteinUhlenbeck:
    theta: float = 0.15
    sigma: float = 0.2
    dt: float = 1.0
    x: float = 0.0

    def sample(self) -> float:
        dx = self.theta * (-self.x) * self.dt + self.sigma * (random.gauss(0.0, 1.0) * (self.dt ** 0.5))
        self.x += dx
        return self.x


@dataclass
class MissingBursts:
    prob_start: float = 0.001
    mean_len: int = 5
    remaining: int = 0

    def step(self) -> bool:
        if self.remaining > 0:
            self.remaining -= 1
            return True
        if random.random() < self.prob_start:
            # geometric length
            self.remaining = max(1, int(random.expovariate(1.0 / max(self.mean_len, 1))))
            return True
        return False


