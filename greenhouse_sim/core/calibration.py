from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Any
import numpy as np


@dataclass
class CalibrationResult:
    params: Dict[str, float]
    loss: float


def least_squares_fit(
    param_names: list[str],
    initial: np.ndarray,
    simulate_fn: Callable[[np.ndarray], np.ndarray],
    target: np.ndarray,
    max_iter: int = 50,
    lr: float = 1e-2,
) -> CalibrationResult:
    """Simple gradient-free coordinate descent for least squares.

    simulate_fn(params) -> trajectory vector; target same shape.
    """
    params = initial.astype(float).copy()
    def loss_fn(p: np.ndarray) -> float:
        pred = simulate_fn(p)
        return float(np.mean((pred - target) ** 2))

    best_loss = loss_fn(params)
    for _ in range(max_iter):
        improved = False
        for i in range(len(params)):
            for delta in (+lr, -lr):
                trial = params.copy(); trial[i] += delta
                l = loss_fn(trial)
                if l < best_loss:
                    best_loss = l
                    params = trial
                    improved = True
        if not improved:
            break
    return CalibrationResult(params={n: float(v) for n, v in zip(param_names, params)}, loss=best_loss)


