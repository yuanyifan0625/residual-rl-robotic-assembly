"""Score held insertion independently of the dense reward."""

from dataclasses import dataclass
from itertools import groupby
from math import inf

import numpy as np

from residual_assembly.evidence import check


@dataclass(frozen=True)
class Criteria:
    min_depth_mm: float = 15.
    max_error_mm: float = 5.
    max_tilt_deg: float = 5.
    max_drift_mm: float = 5.
    hold_steps: int = 5

    def failures(self, row):
        checks = {
            "lost_grip": row["grasped"],
            "outside": row["between"],
            "shallow": row["depth_mm"] >= self.min_depth_mm,
            "off_target": row["error_mm"] <= self.max_error_mm,
            "tilt": max(abs(row[s + "_deg"]) for s in SIDES) <= self.max_tilt_deg,
            "drift": max(row[s + "_shift_mm"] for s in SIDES) <= self.max_drift_mm,
        }
        return [name for name, ok in checks.items() if not ok]

    def score(self, rows):
        if len(rows) < self.hold_steps:
            raise ValueError("Incomplete hold window")
        first, streak = None, 0
        failures = [self.failures(row) for row in rows]
        for i, failed in enumerate(failures):
            streak = 0 if failed else streak + 1
            if streak == self.hold_steps and first is None:
                first = rows[i + 1 - streak]["time_s"]
        reasons = sorted({r for group in failures[-self.hold_steps:] for r in group})
        return dict(success=not reasons, failure_reasons="|".join(reasons), first_stable_s=first)


SIDES = ("left", "right")


def windows(rows):
    """The smallest admissible cap is the largest error in an otherwise valid window."""
    errors = [r["error_mm"] if r["failed"] in ("", "off_target") else inf for r in rows]
    return [max(errors[i:i+5]) for i in range(len(errors)-4)]


def timing(caps, radius):
    """Indices are one-based decision numbers. No confirmation means no time at risk."""
    c = next((i+5 for i, x in enumerate(caps) if x <= radius), None)
    # After a streak, the first failed trailing window identifies the first bad sample.
    loss = next((i+5 for i in range((c or 100)-4, len(caps)) if caps[i] > radius), None)
    recover = next((i+5 for i in range(loss or 100, len(caps)) if caps[i] <= radius), None)
    return dict(c=c, end=caps[-1] <= radius, loss=loss, recover=recover)


def between(env):
    """Require the bottom-face center inside both inner planes and both Y spans.

    Use the straight inner walls below the bevel. This is a center test, not
    a claim of complete geometric clearance. Depth is checked independently.
    """
    block = env.d.body("insert")
    bottom = block.xpos - block.xmat.reshape(3, 3)[:, 2] * env.m.geom("insert").size[2]
    half_x, half_y = np.array(env.scene.side_mm[:2]) / 2000
    for name, inward in zip(SIDES, (1, -1)):
        side = env.d.body(name)
        x, y, _ = side.xmat.reshape(3, 3).T @ (bottom - side.xpos)
        if inward * x < half_x or abs(y) > half_y:
            return False
    return True


def hold(rows):
    """Each sample represents one completed decision. A hold starts four samples before confirmation."""
    check(len(rows) == 100, "A hold analysis requires a full five-second episode")
    criteria = Criteria()
    valid = []
    for i, r in enumerate(rows, 1):
        check(r["step"] == i and abs(r["time_s"] - i / 20) < 1e-9, "Wrong decision clock")
        failures = criteria.failures(r)
        check(r["failed"] == "|".join(failures), "Inconsistent task flags")
        check(abs(r["reward"] + r["distance_m"] + r["tilt_m"]) < 1e-12, "Inconsistent reward")
        valid.append(not failures)
    first = next((i for i in range(5, 101) if all(valid[i-5:i])), None)
    loss = next((i+1 for i in range(first or 100, 100) if not valid[i]), None)
    longest = max((len(list(g)) for ok, g in groupby(valid) if ok), default=0)
    return dict(ever=first is not None, start_step=first-4 if first else None, confirmed=first,
                first_loss=loss, longest_steps=longest, longest_s=longest/20,
                transient=first is not None and not all(valid[-5:]),
                tail="".join("1" if ok else "0" for ok in valid[-5:]))
