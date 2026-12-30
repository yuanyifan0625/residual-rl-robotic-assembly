"""Check early termination, TD targets and the variable-length training clock."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import yaml

from residual_assembly.evidence import check, digest, read
from residual_assembly.evaluation.inspection import samples, verify_metrics
from residual_assembly.evaluation.pd import write_csv
from .verification import check_initial, verify_panel

PLAN = Path("configs/phase14.yaml")


def add_sources(path, bonus, background):
    rows = read(path)
    index = {r["key"]: r for r in rows}
    index["discount"]["change"] = "Mask success only. Bootstrap at external time limits."
    index["horizon"]["change"] = "Up to 100 training steps. Always 100 at evaluation."
    index["hold_steps"]["change"] = "Five consecutive valid actions terminate training episodes"
    index["collect_before_updates"]["change"] = "2000 transitions across variable-length episodes"
    for key, value, unit, reason in (
        ("reward.first_success_bonus", bonus, "m-equivalent", "No extra reward on completion"),
        ("termination.on_success", True, "boolean", "Remove post-completion actions from training"),
        ("termination.evaluation_error_mm", "5 7", "mm", "Keep 5 primary and 7 diagnostic"),
        ("background_evaluation", background, "boolean", "Same snapshot clock and deterministic policy"),
    ):
        rows.append(dict(key=key, value=value, unit=unit, P_R_A="A",
                         source=f"{PLAN} / docs/assumptions.md#phase14", reason=reason,
                         change="Phase 14 training and matched evaluation"))
    write_csv(path, rows)


def load(folder, name):
    return json.loads((folder/name).read_text())


def batch_audit(folder, cfg, name, step, row):
    """Reconstruct both actual MSE gradients without drawing a second minibatch."""
    with np.load(folder/name, allow_pickle=False) as archive:
        data = {k: v[0] for k, v in archive.items()}
    d, rewards = data["terminals"], data["rewards"]
    check(d.shape == rewards.shape == (cfg.td3.batch_size, 1) and np.isin(d, [0., 1.]).all()
          and np.isfinite(rewards).all() and int(row["env_steps"]) == step, "Bad audit batch")
    y = rewards+(1-d)*cfg.td3.discount*np.minimum(data["q1"], data["q2"])
    for i in (1, 2):
        diff = data[f"online{i}"]-y
        np.testing.assert_allclose(data[f"online{i}_grad"], 2*diff/y.size, rtol=1e-5, atol=1e-9)
        np.testing.assert_allclose(float(row[f"q{i}_loss"]), np.mean(diff**2), rtol=1e-5, atol=1e-10)
    return int(d.sum())


def verify_episode(trace, cfg, start, total, bonus):
    streak = 0
    for i, t in enumerate(trace, 1):
        failures = "|".join(cfg.criteria.failures(t))
        streak = 0 if failures else streak+1
        terminal = streak == cfg.criteria.hold_steps
        timeout = i == 100 and not terminal
        pos = start+i
        payment = bonus if terminal else 0.
        check(t["step"] == i and t["env_steps"] == pos and t["replay_index"] == pos-1
              and abs(t["time_s"]-i/20) < 1e-6 and t["failed"] == failures
              and t["terminated"] == terminal and t["truncated"] == timeout
              and t["first_success_bonus"] == payment and t["training_reward"] == t["reward"]+payment
              and (i == len(trace)) == (terminal or timeout or pos == total),
              f"Bad transition at {pos}")
    return "success" if terminal else "timeout" if timeout else "partial"


def verify_shared_start(history, out, first_terminal):
    """The two training trajectories may diverge immediately after the first success."""
    check_initial(history, out, pd_only=True, dual=True)
    for start in range(0, first_terminal, 100):
        length = min(100, first_terminal-start)
        case = f"training/episode_{start//100+1:04d}/contacts.csv"
        check(read(out/case) == read(history/case)[:25*length], "First physics prefix differs")


def verify(out, cfg, bonus, summary, *, history):
    total = cfg.run.check_steps if summary["check"] else cfg.run.train_env_steps
    train = read(out/"train.csv")
    draws = cfg.schedule(total, early=True)[:len(train)]
    schedule = load(out, "schedule.json")
    check(schedule["angles"] == draws and schedule["seed"] == cfg.run.seed, "Wrong reset schedule")
    if history is not None:
        verify_shared_start(history, out, summary["terminals"][0])
    expected = {"success": [], "timeout": [], "partial": []}
    audit = {}
    start = 0
    counts = Counter()
    for n, (r, angle) in enumerate(zip(train, draws, strict=True), 1):
        path = out/f"training/episode_{n:04d}"
        trace = samples(path/"trace.csv")
        reason = verify_episode(trace, cfg, start, total, bonus)
        length = len(trace)
        step = start+length
        ok = reason == "success"
        paid = bonus if ok else 0.
        expected[reason].append(step)
        if reason != "partial":
            counts[str(angle)] += 1
        with (path/"contacts.csv").open("rb") as stream:
            check(sum(1 for _ in stream) == 1+length*25, "Incomplete contact trace")
        check(int(r["episode"]) == n and int(r["angle_deg"]) == angle and int(r["env_steps"]) == step
              and int(r["episode_length"]) == length and r["episode_end_reason"] == reason
              and r["complete"] == str(reason != "partial") and r["success"] == (str(ok) if length == 100 else "")
              and r["confirmation_step"] == (str(length) if ok else "")
              and float(r["first_success_bonus"]) == paid
              and abs(float(r["return_sum"])-sum(t["reward"] for t in trace)) < 1e-10
              and abs(float(r["training_return"])-float(r["return_sum"])-paid) < 1e-10,
              f"Episode summary mismatch {n}")
        for key, at in (("first_batch.npz", 2001), ("terminal_batch.npz", summary["terminal_batch"])):
            if start < at <= step:
                audit[key] = batch_audit(out, cfg, key, at, trace[at-start-1])
        start = step
    updates = total-cfg.run.collect_before_updates
    check(start == total and expected["success"] == summary["terminals"]
          and expected["timeout"] == summary["truncations"] and audit["terminal_batch.npz"] > 0
          and summary["updates"] == dict(actor=(updates+1)//2, q1=updates, q2=updates)
          and summary["replay_size"] == total and summary["all_six_changed"]
          and load(out, "summary.json")["completed_draws"] == counts, "Replay or episode accounting mismatch")
    panel = read(out/"eval.csv")
    steps = verify_panel(cfg, total, panel)
    for r in panel:
        c5, c7 = (int(r[f"confirmation_{mm}mm"] or 101) for mm in (5, 7))
        start_s = r["first_stable_s"]
        check(c5 == (round(float(start_s)*20)+4 if start_s else 101)
              and 5 <= c7 <= c5 <= 101 and r["held_5mm"] == r["success"]
              and r["held_7mm"] in ("True", "False")
              and (r["success"] != "True" or r["held_7mm"] == "True"), "Invalid dual evaluation")
    checkpoints = out/"checkpoints"
    check({f.name for f in checkpoints.glob("step_*.pt") if f.stat().st_size}
          == {f"step_{step:05d}.pt" for step in steps}
          and digest(checkpoints/"final.pt") == digest(checkpoints/f"step_{total:05d}.pt")
          and digest(checkpoints/"best.pt") == digest(checkpoints/f"step_{summary['best_step']:05d}.pt")
          and load(out, "reload.json") == dict(step=total, angles=cfg.start_angles_deg, steps_per_angle=100,
                                             equal=True, tolerance=0, device="cuda:0"), "Checkpoint/reload mismatch")
    for row in panel[-7:]:
        verify_metrics(out/f'angle{int(row["angle_deg"]):+03d}/final', cfg, row)
    return dict(arm=yaml.safe_load((out/"resolved_config.yaml").read_text())["arm"], steps=total, episodes=len(train),
                updates=summary["updates"], eval_rows=len(panel), checkpoints=len(steps),
                end_counts={k: len(v) for k, v in expected.items()}, terminal_batch=summary["terminal_batch"],
                terminal_rows=audit, reload_equal=True, evidence=seal(out))


def seal(out):
    return {k: digest(out/k) for k in ("source.sha256", "image.txt", "versions.txt", "resolved_config.yaml",
                                      "eval.csv", "train.csv", "summary.json", "first_batch.npz",
                                      "terminal_batch.npz", "checkpoints/final.pt", "reload.json")}


def verify_prefix(prior, out):
    for name in ("source.sha256", "image.txt", "versions.txt", "first_batch.npz", "terminal_batch.npz"):
        check(digest(prior/name) == digest(out/name), "Changed since short run: "+name)
    for i, row in enumerate(read(prior/"train.csv"), 1):
        n = int(row["episode_length"])
        for name, length in (("trace", n), ("contacts", n*25)):
            path = f"training/episode_{i:04d}/{name}.csv"
            check(read(prior/path) == read(out/path)[:length], f"Formal prefix changed {path}")
    return dict(check_id=prior.name, matched_steps=2100)
