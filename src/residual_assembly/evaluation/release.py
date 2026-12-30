"""Portable, frozen PD / Phase 9 / 14A benchmark. No training archive is required."""

from collections import defaultdict
from contextlib import closing
import csv
from itertools import batched
from math import isfinite
import os
from pathlib import Path
import random
from statistics import fmean

import numpy as np
from rlkit.torch import pytorch_util as ptu
import torch
import yaml

from residual_assembly.environments.block_insertion import BlockInsertion
from residual_assembly.evidence import PLAN, check, digest, load, load_plan, read, save
from residual_assembly.training.checkpoints import frozen_actor
from residual_assembly.training.config import profile
from residual_assembly.training.insertion import diagnostic
from residual_assembly.training.verification import verify_panel
from .approach import scenario
from .comparison import aggregate, select
from .insertion_td3 import save_trace
from .inspection import check_clock, check_start, fingerprint, samples, verify_actions, verify_commands
from .paired import measure, prepare_start, schedule
from .pd import rollout, summarize
from .success import hold, timing, windows

MODELS = ("pd", "p9", "A")


def table(path, rows):
    """Portable CSVs have LF endings, the original raw trace format stays untouched."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bundled(folder=Path("pretrained")):
    """Pin the archived inference inputs, including the actual resolved task configuration."""
    plan = load_plan()
    manifest = load(folder/"manifest.json")
    check(manifest["plan_sha256"] == digest(PLAN) and manifest["inference_only"]
          and tuple(plan["models"]) == MODELS[1:], "Changed evaluation plan")
    check(digest(folder/"panels.csv") == manifest["panels_sha256"], "Changed selection evidence")
    curve = read(folder/"panels.csv")
    cfg, fixed = profile("phase9", short=False)
    _, early = profile("phase14a", short=False)
    files = {}
    for model, spec in plan["models"].items():
        meta = manifest["models"][model]
        points = [{k: float(r[k]) for k in ("step", "held", "completed", "mean_return")}
                  for r in curve if r["model"] == model]
        check(choose(points, range(0, 500001, 1000)) == meta["selection"], "Selection drift")
        path = folder/meta["file"]
        check(path.parent == folder and not path.is_symlink() and path.is_file()
              and digest(path) == meta["sha256"] == spec["sha256"]
              and meta["step"] == spec["step"] == meta["selection"]["best"],
              f"Invalid checkpoint for {model}")
        expected = fixed if model == "p9" else early
        check(yaml.safe_load(yaml.safe_dump(expected)) == meta["resolved"],
              f"Incompatible settings for {model}")
        files[model] = path, spec["step"]
    return cfg, files


def choose(points, steps):
    """Use the common research ranking. The training logger optimizes a different tie break."""
    check([p["step"] for p in points] == list(steps) and points
          and all(0 <= p["held"] <= p["completed"] <= 7 and isfinite(p["mean_return"])
                  for p in points), "Missing, duplicate or invalid seven-angle evaluation")
    return select(points)


def selection(root, cfg, total):
    rows = read(root/"eval.csv")
    steps = verify_panel(cfg, total, rows)
    points = [dict(step=t, **aggregate(batch))
              for t, batch in zip(steps, batched(rows, 7), strict=True)]
    return choose(points, steps), points


def verify_triplets(rows, cases):
    """Realized X and the full initial state must match within each physical start."""
    check(len(rows) == 3*len(cases), "Missing or extra trial")
    starts = set()
    for case, group in zip(cases, batched(rows, 3), strict=True):
        pos = (case["angle_deg"], group[0]["actual_x_mm"])
        check(pos not in starts, f"Duplicate physical start {pos}")
        starts.add(pos)
        for key, trial in zip(MODELS, group, strict=True):
            check(trial["model"] == key and all(trial[k] == v for k, v in case.items())
                  and trial["start_hash"] == group[0]["start_hash"]
                  and trial["actual_x_mm"] == pos[1], f"Unmatched {key} at {case}")


def score_trace(folder, initial, cfg, key, actors):
    """Score the persisted controls. A missing contact has zero impulse and no timestamp."""
    rows, contacts = (samples(folder/f"{name}.csv") for name in ("trace", "contacts"))
    check_clock(rows, contacts)
    verify_actions(initial, rows, cfg, actors, key)
    if key != "pd":
        verify_commands(rows, cfg.residual_limit_m)
    for r, segment in zip(rows, batched(contacts, 25), strict=True):
        check(r["grip"] == 1 and not r["osc_at_limit"], "Invalid gripper or clipped OSC command")
        for axis in "xyz":
            # CSV prints float32 Actor outputs with fewer digits than applied float64 actions.
            valid = (r["cmd_m_"+axis] == r["pd_m_"+axis] if key == "pd" else
                     np.float32(r["actor_"+axis]) == r["action_"+axis])
            check(valid, f"Invalid {key} control at step {r['step']} axis {axis}")
        for side in ("left_N", "right_N"):
            loads = [s[side] for s in segment]
            check(min(loads) >= 0 and max(loads) == r[side], "Invalid side load")
    metrics = summarize(rows, contacts, cfg.criteria)
    streak = hold(rows)
    caps = windows(rows)
    events = {}
    for radius in (5, 7):
        result = timing(caps, radius)
        events[f"confirmation_{radius}mm"] = result["c"]
        events[f"held_{radius}mm"] = result["end"]
    check(events["confirmation_5mm"] == streak["confirmed"]
          and events["held_5mm"] == metrics["success"], "Inconsistent scoring")
    return dict(**events, first_loss=streak["first_loss"], **{k: metrics[k] for k in (
        "error_mm", "depth_mm", "return_sum", "peak_N", "contact_s", "normal_impulse_Ns",
        "first_contact_s", "failure_reasons")},
        shift_mm=max(metrics[f"peak_{s}_shift_mm"] for s in ("left", "right")),
        tilt_deg=max(metrics[f"peak_{s}_deg"] for s in ("left", "right")))


def protocol(nominal_only=False):
    plan = load_plan()
    reference = [dict(split="nominal", angle_deg=a, eval_seed=0, delta_x_mm=0.)
                 for a in plan["seen"]]
    return reference if nominal_only else reference + schedule(plan)


def stats(trials):
    """Count every case in physical means, condition time to confirmation on completion."""
    confirmed = [r["confirmation_5mm"] for r in trials if r["confirmation_5mm"] is not None]
    return dict(n=len(trials), completed=len(confirmed), held=sum(r["held_5mm"] for r in trials),
                completed_7mm=sum(r["confirmation_7mm"] is not None for r in trials),
                held_7mm=sum(r["held_7mm"] for r in trials),
                loaded=sum(r["contact_s"] > 0 for r in trials),
                confirmation_s=fmean(confirmed)/20 if confirmed else None,
                **{k: fmean(r[k] for r in trials) for k in (
                    "error_mm", "depth_mm", "peak_N", "normal_impulse_Ns", "contact_s",
                    "shift_mm", "tilt_deg", "return_sum")})


def summaries(trials):
    groups = defaultdict(list)
    for t in trials:
        for angle in (None, t["angle_deg"]):
            groups[t["split"], angle, t["model"]].append(t)
    return [dict(split=split, angle_deg=angle, model=key, **stats(group))
            for (split, angle, key), group in groups.items()]


def read_trials(out, *, nominal_only=False):
    """Parse only the portable schema. Validate IDs against the original deterministic draws."""
    trials = read(out/"nominal.csv")
    check(len(trials) == 21, "Expected seven nominal triplets")
    if not nominal_only:
        trials.extend(read(out/"evaluation.csv"))
    for row in trials:
        for k, value in row.items():
            if k in ("split", "model", "failure_reasons") or k.endswith("_hash"):
                continue
            if k.startswith("held_"):
                check(value in ("True", "False"), "Unknown hold score")
                row[k] = value == "True"
            elif k in ("eval_seed", "angle_deg", "step", "confirmation_5mm", "confirmation_7mm", "first_loss"):
                row[k] = int(value) if value else None
            else:
                row[k] = float(value) if value else None
                check(row[k] is None and k == "first_contact_s" or
                      row[k] is not None and isfinite(row[k]), f"Invalid value for {k}")
    verify_triplets(trials, protocol(nominal_only))
    return trials


def reference_trials(folder, files):
    """Fail before simulation if any part of the released baseline is missing or inconsistent."""
    receipt = folder/"verification.json"
    check(receipt.is_file(), "Missing results/verification.json receipt")
    evidence = load(receipt)
    models = {k: dict(step=s, sha256=digest(p)) for k, (p, s) in files.items()}
    check(evidence.get("plan_sha256") == digest(PLAN) and evidence.get("models") == models
          and evidence.get("matching_archived_traces") == 260
          and set(evidence.get("files", {})) == {"evaluation.csv", "nominal.csv", "summary.csv"},
          "Incomplete or incompatible reference receipt")
    for name, expected in evidence["files"].items():
        check((folder/name).is_file() and digest(folder/name) == expected, f"Changed evidence {name}")
    trials = read_trials(folder)
    check(all(t["step"] == (None if t["model"] == "pd" else files[t["model"]][1])
              for t in trials), "Reference checkpoint mismatch")
    return trials


def match_reference(trials, reference):
    """A different platform may produce valid non-identical rollouts. Do not pool them."""
    diffs = []
    for new, old in zip(trials, reference, strict=True):
        changed = [k for k in old if new[k] != old[k]]
        if changed:
            diffs.append({k: old[k] for k in ("split", "angle_deg", "eval_seed", "model")}
                         | {"fields": changed})
    return dict(checked=len(reference), identical=len(reference)-len(diffs),
                differing=len(diffs), first_difference=diffs[0] if diffs else None)


@torch.no_grad()
def collect(out, cfg, files, *, nominal_only=False):
    """Start each controller from a fresh physical preparation. Never update any weights."""
    check(torch.cuda.is_available(), "CUDA is required for the registered inference protocol")
    torch.set_num_threads(1)
    ptu.set_gpu_mode(True, 0)
    random.seed(cfg.run.seed)
    np.random.seed(cfg.run.seed)
    torch.manual_seed(cfg.run.seed)
    actors = {k: frozen_actor(path, step, cfg) for k, (path, step) in files.items()}
    cases, trials = protocol(nominal_only), []
    save(out/"inputs.json", dict(cases=cases, config=cfg.resolved(), device=str(ptu.device),
        models={k: dict(step=t, sha256=digest(p)) for k, (p, t) in files.items()},
        image=os.getenv("ASSEMBLY_IMAGE"), revision=os.getenv("ASSEMBLY_CODE_REVISION"),
        gpu=torch.cuda.get_device_name(0), numpy=np.__version__, torch=torch.__version__))
    with closing(BlockInsertion(cfg.scene, seed=cfg.run.seed)) as env:
        check((env.horizon, env.control_timestep, env.m.opt.timestep) == (100, .05, .002),
              "Unexpected simulation clock")
        for i, case in enumerate(cases, 1):
            a, seed = case["angle_deg"], case["eval_seed"]
            base = out/"traces"/f"seed-{seed}"/scenario(a).name
            base.mkdir(parents=True)
            for key in MODELS:
                folder = base/key
                with diagnostic(env, base, key):
                    pd, setup = prepare_start(env, cfg, case, base, register=key == "pd")
                    initial = load(base/"initial.json")
                    check_start(initial, case)
                    if key == "pd":
                        save_trace(folder, *rollout(env, pd, cfg.criteria, correction=lambda _: np.zeros(3)))
                    else:
                        measure(env, cfg, pd, actors[key], folder)
                    metrics = score_trace(folder, initial, cfg, key, actors)
                trials.append(dict(**case, model=key, step=None if key == "pd" else files[key][1],
                                   target_x_mm=setup["target_x_mm"], actual_x_mm=setup["bottom_mm_x"],
                                   **metrics, **fingerprint(folder)))
            verify_triplets(trials[-3:], [case])
            print(f"[{i:03d}/{len(cases)}] {case['split']} {a:+d}° seed={seed}  "
                  f"PD / P9 / A confirmation: {[t['confirmation_5mm'] for t in trials[-3:]]}", flush=True)
    verify_triplets(trials, cases)
    table(out/"nominal.csv", trials[:21])
    if not nominal_only:
        table(out/"evaluation.csv", trials[21:])
    return trials
