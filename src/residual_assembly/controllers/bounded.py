"""A hand-crafted correction in the same world-frame budget as the proposed actor."""

import numpy as np


LIMIT_M = .005
CLEARANCE_M = .003
GAIN = .5


def bounded(state):
    """Read only goal X and insert X from the pre-action 21D observation."""
    error = float(state[18]) - float(state[9])
    if abs(error) <= CLEARANCE_M:
        return np.zeros(3)
    return np.array([np.clip(GAIN * error, -LIMIT_M, LIMIT_M), 0., LIMIT_M])
