"""Recompute measurements and verify the applied PD, OSC and learned actions."""

import numpy as np

from residual_assembly.algorithms.td3 import predict
from residual_assembly.controllers.pd import CartesianPD
from residual_assembly.evidence import check, digest, read
from .approach import SETUP_LIMITS, scenario
from .pd import summarize


def fingerprint(folder):
    return {name: digest(folder/file) for name, file in (
        ("trace_hash", "trace.csv"), ("contacts_hash", "contacts.csv"), ("start_hash", "../initial.json"))}


def vector(row, key):
    return np.array([row[key + "_" + a] for a in "xyz"])


def delivered_mm(initial, osc):
    """Undo the recorded base-frame normalization independently of cmd_m."""
    return np.asarray(initial["origin_ori"]) @ (np.asarray(initial["scale_m"]) * 1000 * osc)


def check_clock(rows, contacts):
    if ([r["step"] for r in rows] != list(range(1, 101)) or
            [s["step"] for s in contacts] != [i//25+1 for i in range(2500)]):
        raise ValueError("Expected 100 commands with 25 physics samples each")
    for records, clock in ((rows, np.arange(1, 101)*.05), (contacts, np.arange(2500)*.002)):
        if not np.allclose([r["time_s"] for r in records], clock, rtol=0, atol=1e-9):
            raise ValueError("Invalid decision or substep clock")
        if any(not np.isfinite(v) for r in records for v in r.values() if isinstance(v, float)):
            raise ValueError("Non-finite trace")


def samples(path):
    """Restore numeric columns for the same controller and contact metrics used online."""
    def parse(key, value):
        if key in ("failed", "first_side"):
            return value
        if value in ("True", "False"):
            return value == "True"
        if value == "":
            return None
        return int(value) if key == "step" else float(value)

    return [{k: parse(k, v) for k, v in row.items()} for row in read(path)]


def verify_metrics(path, cfg, expected):
    """Re-score the entire trajectory, including unrounded errors and 2 ms contacts."""
    rows, substeps = (samples(path / f"{name}.csv") for name in ("trace", "contacts"))
    clock = list(range(1, 101))
    if ([r["step"] for r in rows] != clock
            or [s["step"] for s in substeps] != [t for t in clock for _ in range(25)]):
        raise ValueError(f"Incomplete trajectory at {path}")
    stats = summarize(rows, substeps, cfg.criteria)
    if any(expected[k] != ("" if v is None else str(v)) for k, v in stats.items()):
        raise ValueError(f"Control metrics differ at {path}")
    for r in rows:
        if r["failed"] != "|".join(cfg.criteria.failures(r)):
            raise ValueError(f"Incorrect step result at {path}")
        for a in "xyz":
            if (r["cmd_m_" + a] != r["pd_m_" + a] + r["residual_m_" + a]
                    or r.get("noise_" + a, 0.) != 0.):
                raise ValueError(f"Incorrect deterministic command at {path}")


def verify_commands(rows, scale):
    for row in rows:
        for axis in "xyz":
            applied = row["action_"+axis]
            residual = scale * applied
            if (row["noise_"+axis] or row["residual_m_"+axis] != residual
                    or row["cmd_m_"+axis] != row["pd_m_"+axis] + residual):
                raise ValueError("Incorrect residual composition or control")


def check_start(initial, case):
    a, setup = case["angle_deg"], initial["setup"]
    target = scenario(a).start_shift_mm + case["delta_x_mm"]
    delta = vector(setup, "bottom_mm") - [target, 0, 30]
    check(initial["seed"] == 3 and initial["arm"] == "OSC_POSITION"
          and initial["scale_m"] == [.05]*3 and initial["frame"] == "base"
          and len(initial["state"]) == 21 and np.isfinite(initial["state"]).all()
          and setup["angle_deg"] == a and target == setup["target_x_mm"] == initial["case"]["start_shift_mm"]
          and not (setup["rejected"] or setup["prep_clipped"] or setup["prep_grip_gaps"])
          and abs(delta).max() <= SETUP_LIMITS["position_mm"]
          and 0 <= setup["tilt_deg"] <= SETUP_LIMITS["tilt_deg"]
          and 0 <= setup["speed_mm_s"] <= SETUP_LIMITS["speed_mm_s"], f"Invalid start {case}")
    return setup


def verify_actions(initial, rows, cfg, actors, model):
    """Use the observation before each command."""
    pd = CartesianPD(cfg.gains)
    pd.reset(cfg.scene.goal, initial["offset_m"])
    state = np.array(initial["state"], dtype=np.float32)
    fields = ("ee_m", "force_N", "torque_Nm", "insert_m", "left_m", "right_m", "goal_m")
    for i, r in enumerate(rows):
        pre = vector(r, "pre_m")
        fb = pd.command(pre, rows[i-1]["time_s"] if i else 0.)
        expected = [fb.p_m, fb.d_m, fb.dx_m, fb.previous_m, fb.velocity_m_s, fb.error_m,
                    state[:3], cfg.scene.goal, pre + vector(r, "actual_m")]
        actual = [vector(r, k) for k in ("p_m", "d_m", "pd_m", "previous_m", "velocity_m_s", "error_m",
                                         "pre_m", "goal_m", "ee_m")]
        check(np.max(np.abs(np.subtract(expected, actual))) <= 1e-6 and abs(fb.dt_s-r["dt_s"]) <= 1e-9
              and np.max(abs(delivered_mm(initial, vector(r, "osc")) - vector(r, "cmd_m")*1000)) <= 1e-6,
              f"PD or OSC mismatch at step {i+1}")
        if model == "pd":
            check(not vector(r, "residual_m").any(), f"Nonzero baseline at step {i+1}")
        else:
            action = predict(actors[model], state)
            check(np.array_equal(action, vector(r, "action")), f"Actor mismatch at step {i+1}")
        state = np.concatenate([vector(r, key) for key in fields]).astype(np.float32)
