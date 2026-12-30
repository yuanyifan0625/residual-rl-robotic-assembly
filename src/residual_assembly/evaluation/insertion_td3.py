"""Matched bearing panels, kept separate from the training simulator and replay."""

import random
from contextlib import contextmanager

import numpy as np
import torch

from residual_assembly.controllers.bounded import bounded
from residual_assembly.evaluation.pd import rollout, summarize, write_csv
from residual_assembly.training.insertion import Correction, episode, reset_at
from .success import timing, windows


@contextmanager
def evaluating(policy):
    """Shield all training RNG streams, including torch noise on the GPU."""
    python, numpy, training = random.getstate(), np.random.get_state(), policy.training
    try:
        with torch.random.fork_rng(devices=[0]), torch.no_grad():
            policy.eval()
            yield
    finally:
        policy.train(training)
        random.setstate(python)
        np.random.set_state(numpy)


def save_trace(path, rows, contacts):
    path.mkdir(parents=True, exist_ok=True)
    write_csv(path / "trace.csv", rows)
    write_csv(path / "contacts.csv", contacts)


def baselines(env, cfg, policy, out, check):
    """Register each start once. Zero-residual equality covers every sample and substep."""
    setups, results = [], []
    with evaluating(policy):
        for angle in cfg.start_angles_deg:
            folder = out / f"angle{angle:+03d}"
            pd, setup = reset_at(env, cfg, angle, out, register=True)
            setups.append(setup)
            write_csv(out / "starts.csv", setups)
            rows, contacts = rollout(env, pd, cfg.criteria, correction=lambda _: np.zeros(3))
            save_trace(folder / "pd_only", rows, contacts)
            metrics = summarize(rows, contacts, cfg.criteria)
            results.append(dict(mode="pd_only", angle_deg=angle, **metrics))
            if angle == cfg.comparison_deg:
                write_csv(out / "trace_pd.csv", rows)
            if check:
                pd, _ = reset_at(env, cfg, angle, out)
                zero, samples, _ = episode(env, cfg, pd, Correction(cfg, policy, zero=True))
                if contacts != samples or any(any(a[k] != b[k] for k in a)
                                              for a, b in zip(rows, zero, strict=True)):
                    raise AssertionError(f"Zero correction diverged at {angle} degrees")
                pd, _ = reset_at(env, cfg, angle, out)
                rule, samples = rollout(env, pd, cfg.criteria, correction=bounded)
                save_trace(folder / "bounded", rule, samples)
                results.append(dict(mode="bounded", angle_deg=angle,
                                    **summarize(rule, samples, cfg.criteria)))
            write_csv(out / "baselines.csv", results)
            print(f"Start {angle:+d}°   X={setup['bottom_mm_x']:.3f} mm   PD={metrics['success']}")
        if check:
            pd, _ = reset_at(env, cfg, cfg.comparison_deg, out)
            rows, _, _ = episode(env, cfg, pd, Correction(cfg, policy), steps=1, use_pd=False)
            row = rows[0]
            if pd.previous_s is not None or any(row["pd_m_"+a] or
                    row["cmd_m_"+a] != row["residual_m_"+a] for a in "xyz"):
                raise AssertionError("only_td3 used PD")
            write_csv(out / "only_td3.csv", rows)
    return results


def evaluate(env, cfg, policy, out, step, *, label=None, dual=False):
    """Run each angle once, without exploration or a learner. Keep final and initial traces."""
    results = []
    with evaluating(policy):
        for angle in cfg.start_angles_deg:
            pd, _ = reset_at(env, cfg, angle, out)
            rows, contacts, metrics = episode(env, cfg, pd, Correction(cfg, policy))
            if dual:
                caps = windows(rows)
                for mm in (5, 7):
                    score = timing(caps, mm)
                    metrics[f"confirmation_{mm}mm"] = score["c"]
                    metrics[f"held_{mm}mm"] = score["end"]
            results.append(dict(seed=cfg.run.seed, env_steps=step, mode=cfg.mode,
                                angle_deg=angle, **metrics))
            if label:
                save_trace(out / f"angle{angle:+03d}" / label, rows, contacts)
                if angle == cfg.comparison_deg:
                    write_csv(out / f"trace_{label}.csv", rows)
    return results


def rank(panel):
    return sum(r["success"] for r in panel), float(np.mean([r["return_sum"] for r in panel]))
