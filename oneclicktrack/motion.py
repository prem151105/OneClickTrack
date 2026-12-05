"""Motion models for the object centre, in patch coordinates (row, col)."""
from __future__ import annotations

import numpy as np


class KalmanCV:
    """Constant-velocity Kalman filter, state = [row, col, v_row, v_col] (as in SORT-style trackers).

    Besides a better velocity estimate than an exponential average, it gives an *uncertainty* that grows
    while the object is hidden; the tracker widens its search prior with it during occlusion.
    """

    def __init__(self, center: np.ndarray, process_noise: float = 0.05, measure_noise: float = 0.5):
        self.x = np.array([center[0], center[1], 0.0, 0.0], float)
        self.P = np.diag([1.0, 1.0, 4.0, 4.0])
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        q = process_noise
        self.Q = np.diag([q, q, q * 2, q * 2])
        self.R = np.eye(2) * measure_noise

    def predict(self, freeze_velocity: bool = False) -> np.ndarray:
        if freeze_velocity:
            self.x[2:] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].copy()

    def update(self, z: np.ndarray):
        y = np.asarray(z, float) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    @property
    def center(self) -> np.ndarray:
        return self.x[:2].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[2:].copy()

    @property
    def sigma(self) -> float:
        """Position standard deviation (patches)."""
        return float(np.sqrt(max(self.P[0, 0], self.P[1, 1])))


class EmaMotion:
    """The simple baseline: last centre + exponentially smoothed velocity; no uncertainty."""

    def __init__(self, center: np.ndarray, alpha: float = 0.4):
        self.c = np.asarray(center, float).copy()
        self.v = np.zeros(2)
        self.alpha = alpha
        self.pred = self.c.copy()

    def predict(self, freeze_velocity: bool = False) -> np.ndarray:
        if freeze_velocity:
            self.v[:] = 0.0
        self.pred = self.c + self.v
        return self.pred.copy()

    def update(self, z: np.ndarray):
        z = np.asarray(z, float)
        self.v = (1 - self.alpha) * self.v + self.alpha * (z - self.c)
        self.c = z.copy()

    def coast(self):
        self.v *= 0.5

    @property
    def center(self) -> np.ndarray:
        return self.c.copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.v.copy()

    @property
    def sigma(self) -> float:
        return 0.0
