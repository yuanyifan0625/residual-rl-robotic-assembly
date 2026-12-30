"""Bridge the existing Sawyer trajectory recorder to a 3D residual policy."""

import json
from contextlib import contextmanager

import numpy as np

from residual_assembly.algorithms.td3 import predict
from residual_assembly.evaluation.approach import prepare
from residual_assembly.evaluation.pd import rollout, summarize, vector_fields


@contextmanager
def diagnostic(env, out, phase, learner=None):
    """Preserve current physical state even when env.step or inference raises early."""
    try:
        yield
    except Exception:
        previous = {} if learner is None else {
            "last_observed_" + key: value for key, value in learner.last.items()}
        np.savez(out / "failure.npz", phase=phase, timestep=env.timestep, time_s=env.d.time,
                 qpos=env.d.qpos, qvel=env.d.qvel, ctrl=env.d.ctrl, **previous)
        raise


def residual_action(raw, noise):
    """Clip in actor units before scaling. Keep the original Gaussian draw for audits."""
    raw, noise = np.asarray(raw), np.asarray(noise)
    if raw.shape != (3,) or noise.shape != (3,) or not np.isfinite([raw, noise]).all():
        raise ValueError("Invalid actor output or exploration")
    return np.clip(raw + noise, -1., 1.)


class Correction:
    """One actor prediction per decision. Only training supplies a learner."""

    def __init__(self, cfg, policy, learner=None, *, zero=False):
        self.cfg, self.policy, self.learner = cfg, policy, learner
        self.zero = zero

    def __call__(self, state):
        self.raw = predict(self.policy, state)
        sigma = self.cfg.td3.exploration_sigma
        # Same draw and clip as rlkit GaussianStrategy with fixed sigma.
        self.noise = np.random.normal(size=3) * sigma if self.learner else np.zeros(3)
        self.action = residual_action(self.raw, self.noise)
        if self.zero:
            self.action.fill(0)
        return self.action * self.cfg.residual_limit_m

    def observe(self, before, after, row, *, terminated, truncated):
        for name, values in (("actor", self.raw), ("noise", self.noise), ("action", self.action)):
            row.update(vector_fields(name, values))
        row.update(terminated=terminated, truncated=truncated,
                   action_clipped=bool(np.any(abs(self.raw + self.noise) > 1.)))
        if self.learner:
            self.learner.observe(before, self.action, after, row)


def reset_at(env, cfg, angle, out, *, register=False):
    """Always prepare physically, then compare the entire initial state with the baseline."""
    pd, initial, _, _ = prepare(env, cfg.gains, angle)
    path = out / f"angle{angle:+03d}"
    path.mkdir(exist_ok=True)
    record = path / "initial.json"
    setup = initial["setup"]
    if register:
        record.write_text(json.dumps(initial, allow_nan=False, indent=2) + "\n")
    if (setup["rejected"] or setup["prep_clipped"] or setup["prep_grip_gaps"]
            or initial != json.loads(record.read_text())):
        (path / "rejected.json").write_text(json.dumps(initial, indent=2))
        raise RuntimeError(f"Invalid or unmatched physical start at {angle} degrees")
    if env.horizon != 100 or env.control_timestep != .05 or env.m.opt.timestep != .002:
        raise RuntimeError("Unexpected insertion time base")
    return pd, setup


def episode(env, cfg, pd, correction, *, steps=None, use_pd=True):
    """Collect one episode, including a partial final episode at the step budget."""
    rows, contacts = rollout(env, pd, cfg.criteria, correction=correction,
                             on_transition=correction.observe, steps=steps, use_pd=use_pd)
    complete = len(rows) == env.horizon or rows[-1]["terminated"]
    metrics = summarize(rows, contacts, cfg.criteria, complete=complete)
    if len(rows) < env.horizon and complete:
        # Early success cannot establish performance at decisions 96–100.
        metrics.update(success=None, failure_reasons="")
    metrics.update(complete=complete, distance_cost_m=sum(r["distance_m"] for r in rows),
                   tilt_cost_m=sum(r["tilt_m"] for r in rows),
                   clipped_actions=sum(r["action_clipped"] for r in rows))
    return rows, contacts, metrics
