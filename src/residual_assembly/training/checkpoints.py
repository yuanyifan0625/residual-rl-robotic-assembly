"""Atomic inference checkpoints and clean-process replay verification."""

import csv
import json
import sys
from pathlib import Path

import torch
import yaml
from rlkit.torch import pytorch_util as ptu

from residual_assembly.algorithms.td3 import make_actor
from residual_assembly.controllers.pd import Gains
from residual_assembly.environments.block_insertion import BlockInsertion
from residual_assembly.environments.scene import Scene
from residual_assembly.evaluation.success import Criteria
from residual_assembly.training.config import Experiment, Run, TD3
from residual_assembly.training.insertion import Correction, episode, reset_at


def save(trainer, step, path):
    names = ("policy", "qf1", "qf2", "target_policy", "target_qf1", "target_qf2")
    snapshot = {name: getattr(trainer, name).state_dict() for name in names}
    temp = path.with_suffix(".tmp")
    torch.save(dict(step=step, inference_only=True, **snapshot), temp)
    temp.replace(path)


def load_experiment(out):
    data = yaml.safe_load((out / "resolved_config.yaml").read_text())
    return Experiment(**{k: data[k] for k in Experiment.__dataclass_fields__ if k not in
                        ("scene", "gains", "criteria", "td3", "run")},
                      scene=Scene(**data["scene"]), gains=Gains(**data["gains"]),
                      criteria=Criteria(**data["criteria"]), td3=TD3(**data["td3"]), run=Run(**data["run"]))


def frozen_actor(path, step, cfg):
    saved = torch.load(path, weights_only=True, map_location=ptu.device)
    if saved["step"] != step or not saved["inference_only"]:
        raise ValueError(f"Wrong checkpoint: {path}")
    actor = make_actor(21, 3, cfg.td3.hidden_sizes)
    actor.load_state_dict(saved["policy"])
    return actor.eval().requires_grad_(False)


def verify_final(out):
    """Require identical deterministic actions, observations and metrics on all starts."""
    cfg = load_experiment(out)
    torch.set_num_threads(1)
    ptu.set_gpu_mode(True, 0)
    saved = torch.load(out / "checkpoints/final.pt", weights_only=True, map_location=ptu.device)
    actor = make_actor(21, 3, cfg.td3.hidden_sizes)
    actor.load_state_dict(saved["policy"])
    actor.eval()
    with (out / "eval.csv").open() as stream:
        panel = {int(r["angle_deg"]): r for r in csv.DictReader(stream)
                 if int(r["env_steps"]) == saved["step"] and r["mode"] == cfg.mode}
    env = BlockInsertion(cfg.scene, seed=cfg.run.seed)
    try:
        for angle in cfg.start_angles_deg:
            pd, _ = reset_at(env, cfg, angle, out)
            rows, _, metrics = episode(env, cfg, pd, Correction(cfg, actor))
            trace = out / f"angle{angle:+03d}" / "final/trace.csv"
            with trace.open() as stream:
                for expected, row in zip(csv.DictReader(stream), rows, strict=True):
                    for key, value in row.items():
                        if str(value) != expected[key]:
                            raise AssertionError((angle, row["step"], key, value, expected[key]))
            for key, value in metrics.items():
                if ("" if value is None else str(value)) != panel[angle][key]:
                    raise AssertionError((angle, key, value, panel[angle][key]))
    finally:
        env.close()
    report = dict(step=saved["step"], angles=cfg.start_angles_deg, steps_per_angle=env.horizon,
                  equal=True, tolerance=0, device=str(ptu.device))
    (out / "reload.json").write_text(json.dumps(report, indent=2))
    print("PASS fresh-process reload", report)


if __name__ == "__main__":
    verify_final(Path(sys.argv[1]))
