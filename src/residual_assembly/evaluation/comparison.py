"""Seven-start aggregation and the two explicit checkpoint rankings."""

from math import isfinite
from statistics import fmean

import numpy as np

from residual_assembly.evidence import check


def confirmation(row):
    """first_stable_s is the first post-action sample of the first qualifying streak."""
    check(row["success"] in ("True", "False"), "Unknown held result")
    if row["first_stable_s"] == "":
        check(row["success"] == "False", "Held without completion")
        return None
    start = float(row["first_stable_s"]) * 20
    check(isfinite(start) and abs(round(start) - start) < 1e-7 and 1 <= round(start) <= 96,
          "Invalid five-decision clock")
    check(round(start) < 96 or row["success"] == "True", "First confirmation at 100 implies hold")
    return round(start) + 4


def aggregate(rows):
    check(rows, "Empty comparison")
    c = sum(confirmation(r) is not None for r in rows)
    h = sum(r["success"] == "True" for r in rows)
    def average(key):
        return fmean(float(r[key]) for r in rows)
    return dict(n=len(rows), completed=c, held=h, lost=c-h, never=len(rows)-c,
                completion_pct=100*c/len(rows), held_pct=100*h/len(rows),
                mean_return=float(np.mean([float(r["return_sum"]) for r in rows])),
                peak_N=average("peak_N"), impulse_Ns=average("normal_impulse_Ns"),
                slip_mm=average("peak_slip_mm"), error_mm=average("error_mm"),
                depth_mm=average("depth_mm"), shift_mm=fmean(max(float(r[f"peak_{s}_shift_mm"])
                                                               for s in ("left", "right")) for r in rows))


def select(points):
    def rank(p):
        return p["held"], p["mean_return"], -p["step"]
    return dict(final=max(p["step"] for p in points),
                best=max(points, key=lambda p: (p["completed"], *rank(p)))["step"],
                historical=max(points, key=rank)["step"])
