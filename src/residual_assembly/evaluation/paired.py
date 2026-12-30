"""Paired, seeded starts and frozen-policy measurement."""

import json

import numpy as np

from residual_assembly.evidence import check, save
from residual_assembly.training.insertion import Correction, episode
from .approach import prepare, scenario
from .insertion_td3 import save_trace
from .inspection import check_clock, verify_commands
from .success import timing, windows


def schedule(plan):
    """Each draw depends only on the case, never on iteration order or the actor."""
    seeds, limit = plan["eval_seeds"], plan["x_jitter_mm"]
    angles = plan["seen"] + plan["interpolation"]
    check(len(plan["seen"]) == 7 and sorted(plan["interpolation"]) == [-50, -40, -15, 15, 40, 50]
          and all(type(a) is int and abs(a) <= 55 for a in angles)
          and len(set(angles)) == 13, "Expected 13 distinct nominal starts")
    check(all(type(s) is int for s in seeds) and sorted(seeds) == list(range(1001, 1011))
          and type(limit) in (float, int) and limit == 1.,
          "Expected ten evaluation seeds and ±1 mm in X")
    cases = []
    for split in ("seen", "interpolation"):
        for angle in plan[split]:
            for seed in seeds:
                rng = np.random.Generator(np.random.PCG64([seed, angle + 90]))
                cases.append(dict(split=split, angle_deg=angle, eval_seed=seed,
                                  delta_x_mm=rng.uniform(-limit, limit)))
    return cases


def prepare_start(env, cfg, case, folder, *, register):
    """Prepare the arm afresh for each controller. Require every recorded field to match before inference."""
    angle, delta = case["angle_deg"], case["delta_x_mm"]
    pd, initial, prep, _ = prepare(env, cfg.gains, angle, x_jitter_mm=delta)
    setup = initial["setup"]
    record = folder/"initial.json"
    target = scenario(angle).start_shift_mm + delta
    if register:
        check(not record.exists(), f"Start already recorded in {folder}")
        save(record, initial)
    if (setup["rejected"] or setup["prep_clipped"] or setup["prep_grip_gaps"]
            or not target == setup["target_x_mm"] == prep[-1]["requested_shift_mm"]
            or initial["state"] != env.state().tolist() or initial != json.loads(record.read_text())):
        save(folder/"rejected.json", initial)
        raise ValueError(f"Rejected or unmatched start at {folder}")
    return pd, setup


def measure(env, cfg, pd, actor, dest):
    """No learner, exploration, bonus or early exit. Score both radii on the same trace."""
    rows, contacts, metrics = episode(env, cfg, pd, Correction(cfg, actor))
    save_trace(dest, rows, contacts)
    check_clock(rows, contacts)
    verify_commands(rows, cfg.residual_limit_m)
    for r in rows:
        check(not r["terminated"] and r["truncated"] == (r["step"] == 100)
              and all(r["actor_"+a] == r["action_"+a] for a in "xyz"),
              f"Changed action or horizon at {dest} step {r['step']}")
    caps = windows(rows)
    for mm in (5, 7):
        event = timing(caps, mm)
        metrics[f"confirmation_{mm}mm"] = event["c"]
        metrics[f"held_{mm}mm"] = event["end"]
    check(metrics["held_5mm"] == metrics["success"]
          and bool(metrics["confirmation_5mm"]) == (metrics["first_stable_s"] is not None),
          "Inconsistent completion or hold")
    return metrics
