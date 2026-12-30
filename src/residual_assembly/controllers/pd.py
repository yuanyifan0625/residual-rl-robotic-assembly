"""One world-frame Cartesian increment per control sample, all in SI units."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Gains:
    kp: float
    kd_s: float
    limit_m: float

    def __post_init__(self):
        values = (self.kp, self.kd_s, self.limit_m)
        if not np.isfinite(values).all() or self.kp <= 0 or self.kd_s < 0 or self.limit_m <= 0:
            raise ValueError("Expected positive Kp and limit, and nonnegative Kd")

    @classmethod
    def load(cls, path="configs/pd.yaml"):
        return cls(**yaml.safe_load(Path(path).read_text()))


@dataclass(frozen=True)
class Command:
    previous_m: np.ndarray
    dt_s: float
    error_m: np.ndarray
    velocity_m_s: np.ndarray
    p_m: np.ndarray
    d_m: np.ndarray
    dx_m: np.ndarray


def xyz(value):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("Expected a finite XYZ vector")
    return vector.copy()


class CartesianPD:
    def __init__(self, gains):
        self.gains = gains
        self.goal_m = None

    def reset(self, insert_goal_m, grip_offset_m):
        """Freeze the measured insert-to-site offset for this episode."""
        self.goal_m = xyz(insert_goal_m) - xyz(grip_offset_m)
        self.previous_m = self.previous_s = None

    def command(self, ee_m, time_s):
        """Sample once before env.step. The first derivative after reset is zero."""
        if self.goal_m is None or not np.isfinite(time_s):
            raise ValueError("Reset first and supply finite simulation time")
        current = xyz(ee_m)
        previous, dt = current.copy(), 0.
        if self.previous_s is not None:
            previous, dt = self.previous_m, time_s - self.previous_s
            if dt <= 0:
                raise ValueError("One update per strictly increasing simulation timestamp")
        velocity = (current - previous) / dt if dt else np.zeros(3)
        error = self.goal_m - current
        p = self.gains.kp * error
        d = -self.gains.kd_s * velocity
        dx = np.clip(p + d, -self.gains.limit_m, self.gains.limit_m)
        self.previous_m, self.previous_s = current, time_s
        return Command(previous, dt, error, velocity, p, d, dx)
