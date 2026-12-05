"""Simple baseline forecasters (CO4: moving average and naive references).

Every function takes the history of one series as a 1-D array and returns
``horizon`` forecast values. They are deliberately tiny: advanced models must
beat these to justify their complexity.
"""
from __future__ import annotations

import numpy as np


def naive(history: np.ndarray, horizon: int) -> np.ndarray:
    """Repeat the last observed value."""
    return np.repeat(float(history[-1]), horizon)


def seasonal_naive(history: np.ndarray, horizon: int, season: int = 7) -> np.ndarray:
    """Repeat the last full season (weekly pattern by default)."""
    if len(history) < season:
        return naive(history, horizon)
    last = np.asarray(history[-season:], dtype=float)
    reps = int(np.ceil(horizon / season))
    return np.tile(last, reps)[:horizon]


def moving_average(history: np.ndarray, horizon: int, window: int = 7) -> np.ndarray:
    """Flat forecast equal to the mean of the last ``window`` observations."""
    window = max(1, min(window, len(history)))
    return np.repeat(float(np.mean(history[-window:])), horizon)
