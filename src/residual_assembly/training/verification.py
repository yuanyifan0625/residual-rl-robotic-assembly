"""Verify the warm-up, saved evaluations and fixed-length training data."""

import json
from math import isfinite
from pathlib import Path

import torch

from residual_assembly.evidence import digest, read
from residual_assembly.evaluation.inspection import verify_metrics
from residual_assembly.evaluation.pd import write_csv


def write_sources(path, cfg):
    rows = read(Path("configs/sources.csv"))
    if cfg.run.check_steps != 128:
        field = next(r for r in rows if r["key"] == "check_steps")
        field.update(value=cfg.run.check_steps, change="100 updates after warm-up")
    write_csv(path, rows)


def check_start(source, out, *, pd_only=False):
    """Exact comparison before updates, including all six network initializations."""
    check_initial(source, out, pd_only=pd_only)
    for name in ("training/episode_0001/trace.csv", "training/episode_0001/contacts.csv"):
        if digest(source / name) != digest(out / name):
            raise ValueError(f"Start differs at {name}")


def check_initial(source, out, *, pd_only, dual=False):
    """Compare reset, PD, networks and evaluation independently of training trace schema."""
    if pd_only:
        # Short checks include an extra hand-controller panel absent from full runs.
        def baseline(folder):
            return [row for row in read(folder / "baselines.csv") if row["mode"] == "pd_only"]
        if baseline(source) != baseline(out):
            raise ValueError("PD baselines differ")
    elif digest(source / "baselines.csv") != digest(out / "baselines.csv"):
        raise ValueError("Start differs at baselines.csv")
    if digest(source / "starts.csv") != digest(out / "starts.csv"):
        raise ValueError("Start differs at starts.csv")
    def initial(folder):
        return torch.load(folder / "checkpoints/step_00000.pt", map_location="cpu", weights_only=True)
    old, new = initial(source), initial(out)
    for key in ("policy", "qf1", "qf2", "target_policy", "target_qf1", "target_qf2"):
        if old[key].keys() != new[key].keys() or any(
                not torch.equal(old[key][k], new[key][k]) for k in old[key]):
            raise ValueError(f"Initial weights differ for {key}")
    old_rows, new_rows = read(source / "eval.csv")[:7], read(out / "eval.csv")[:7]
    if dual:
        new_rows = [{k: row[k] for k in old_rows[0]} for row in new_rows]
    if old_rows != new_rows:
        raise ValueError("Step zero assessment differs")


def check_progress(out, cfg, step, counts):
    train = read(out / "train.csv")
    if len(train) != step // 100:
        raise ValueError("Incomplete episode count")
    for i, (row, angle) in enumerate(zip(train, cfg.schedule(step), strict=True), 1):
        updates = max(0, i * 100 - cfg.run.collect_before_updates)
        expected = dict(actor=(updates + 1) // 2, q1=updates, q2=updates)
        if (int(row["episode"]) != i or int(row["env_steps"]) != 100*i
                or int(row["angle_deg"]) != angle or row["complete"] != "True"
                or row["success"] not in ("True", "False") or not isfinite(float(row["return_sum"]))
                or int(row["seed"]) != cfg.run.seed or row["mode"] != cfg.mode
                or any(int(row[k + "_updates"]) != n for k, n in expected.items())
                or any(not isfinite(float(row[k + "_loss"])) for k in expected if updates)):
            raise ValueError(f"Training data mismatch at episode {i}")
    if counts != expected:
        raise ValueError("Live update counters disagree with expected Adam steps")


def verify_panel(cfg, total, rows):
    """Match every saved evaluation to its step, angle and training seed."""
    steps = [*range(0, total, cfg.run.eval_every_steps), total]
    expected = ((step, angle) for step in steps for angle in cfg.start_angles_deg)
    for row, (step, angle) in zip(rows, expected, strict=True):
        if (int(row["env_steps"]) != step or int(row["angle_deg"]) != angle
                or int(row["seed"]) != cfg.run.seed or row["mode"] != cfg.mode
                or row["complete"] != "True" or row["success"] not in ("True", "False")
                or not all(isfinite(float(row[k])) for k in ("return_sum", "error_mm", "depth_mm"))):
            raise ValueError(f"Invalid evaluation at {step} / {angle}")
    return steps



def verify_warmup(out, cfg):
    """Read completed records only. A mismatch stops the pair before the long run."""
    warmup = cfg.run.collect_before_updates
    first = json.loads((out / "transition.json").read_text())["update_at_step"]
    row = read(out / f"training/episode_{warmup // 100 + 1:04d}/trace.csv")[0]
    if (first != warmup + 1 or int(row["env_steps"]) != first
            or any(int(row[f"{key}_updates"]) != 1 for key in ("actor", "q1", "q2"))):
        raise ValueError("Unexpected first training update")
    return dict(first_update=first)


def verify_run(out, cfg, summary):
    """Validate evidence before publishing a completion marker, independent of scores."""
    total = cfg.run.check_steps if summary["check"] else cfg.run.train_env_steps
    schedule = json.loads((out / "schedule.json").read_text())
    reload = json.loads((out / "reload.json").read_text())
    if (summary["steps"] != total or summary["seed"] != cfg.run.seed or not summary["reload_equal"]
            or schedule["angles"] != cfg.schedule(total) or schedule["seed"] != cfg.run.seed
            or reload != dict(step=total, angles=cfg.start_angles_deg, steps_per_angle=100,
                              equal=True, tolerance=0, device=cfg.run.device)):
        raise ValueError("Incomplete Phase 9 schedule, updates or CUDA reload")
    check_progress(out, cfg, total, summary["updates"])
    rows = read(out / "eval.csv")
    steps = verify_panel(cfg, total, rows)
    folder = out / "checkpoints"
    expected = {f"step_{step:05d}.pt" for step in steps}
    if ({file.name for file in folder.glob("step_*.pt") if file.stat().st_size} != expected
            or digest(folder / "final.pt") != digest(folder / f"step_{total:05d}.pt")):
        raise ValueError("Missing or mismatched inference checkpoints")
    # Audit each saved 100-command trace and its 2,500 physics samples with the original scorer.
    pd = [row for row in read(out / "baselines.csv") if row["mode"] == "pd_only"]
    if [int(row["angle_deg"]) for row in pd] != cfg.start_angles_deg:
        raise ValueError("Incomplete fixed PD panel")
    for label, panel in (("pd_only", pd), ("final", rows[-len(pd):])):
        for row in panel:
            case = out / f'angle{int(row["angle_deg"]):+03d}' / label
            verify_metrics(case, cfg, row)
    return dict(seed=cfg.run.seed, actor_lr=cfg.td3.policy_learning_rate, check=summary["check"],
                steps=total, episodes=len(schedule["angles"]), eval_rows=len(rows), checkpoints=len(steps),
                updates=summary["updates"], reload=reload, verified_trajectories=2*len(pd),
                **verify_warmup(out, cfg))


def compare_prefix(reference, out, cfg):
    """Compare the first 2,100 steps of the short and formal jobs."""
    check_start(reference, out, pd_only=True)
    names = ["scene.xml", "transition.json"]
    for angle in cfg.start_angles_deg:
        root = f"angle{angle:+03d}"
        names.append(f"{root}/initial.json")
        names.extend(f"{root}/{mode}/{name}.csv" for mode in ("pd_only", "step0")
                     for name in ("trace", "contacts"))
    complete = 21
    names.extend(f"training/episode_{i:04d}/{name}.csv" for i in range(1, complete+1)
                 for name in ("trace", "contacts"))
    for name in names:
        if digest(reference / name) != digest(out / name):
            raise ValueError(f"Mismatch in the common prefix: {name}")
    for name, count in (("eval", 21), ("train", complete)):
        rows = read(out / f"{name}.csv")[:count]
        if len(rows) != count or rows != read(reference / f"{name}.csv")[:count]:
            raise ValueError(f"The common {name} panel differs")
    for folder in (out, reference):
        if json.loads((folder / "schedule.json").read_text())["angles"][:21] != cfg.schedule(2100):
            raise ValueError("Start schedule differs")
