"""Read one insertion experiment and resolve the shared scene and PD exactly once."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path

import numpy as np
import yaml

from residual_assembly.controllers.pd import Gains
from residual_assembly.evidence import load_plan
from residual_assembly.environments.scene import Scene
from residual_assembly.evaluation.approach import HOLD, MOVE, SETUP_LIMITS
from residual_assembly.evaluation.success import Criteria


@dataclass(frozen=True)
class TD3:
    hidden_sizes: list
    policy_learning_rate: float
    qf_learning_rate: float
    discount: float
    tau: float
    policy_and_target_update_period: int
    target_policy_noise: float
    target_policy_noise_clip: float
    exploration_sigma: float
    batch_size: int
    replay_size: int

    def trainer_options(self):
        """Forward the upstream TD3 parameters without replay or exploration options."""
        opts = asdict(self)
        for key in ("exploration_sigma", "batch_size", "replay_size"):
            del opts[key]
        return opts


@dataclass(frozen=True)
class Run:
    seed: int
    device: str
    train_env_steps: int
    collect_before_updates: int
    eval_every_steps: int
    check_steps: int


@dataclass(frozen=True)
class Experiment:
    environment: str
    pd: str
    mode: str
    start_angles_deg: list
    comparison_deg: int
    residual_limit_m: float
    td3: TD3
    run: Run
    scene: Scene
    gains: Gains
    criteria: Criteria = Criteria()

    @classmethod
    def load(cls, path):
        raw = yaml.safe_load(Path(path).read_text())
        raw["td3"] = TD3(**raw["td3"])
        raw["run"] = Run(**raw["run"])
        return cls(**raw, scene=Scene.load(raw["environment"]), gains=Gains.load(raw["pd"]))

    def __post_init__(self):
        t, r = self.td3, self.run
        if self.mode != "residual_td3" or r.device != "cuda:0" or self.gains.kd_s <= 0:
            raise ValueError("Insertion training requires residual_td3, CUDA 0 and nonzero PD damping")
        angles = self.start_angles_deg
        if (not isinstance(angles, list) or not angles or type(self.comparison_deg) is not int
                or any(type(a) is not int or abs(a) > 70 for a in angles)
                or len(set(angles)) != len(angles) or self.comparison_deg not in angles):
            raise ValueError("Specify unique signed bearings and a matching comparison bearing")
        if (not isinstance(t.hidden_sizes, list) or not t.hidden_sizes or
                any(type(i) is not int or i < 1 for i in (
                    *t.hidden_sizes, t.batch_size, t.replay_size, t.policy_and_target_update_period,
                    r.train_env_steps, r.collect_before_updates, r.eval_every_steps, r.check_steps))):
            raise ValueError("Positive integer step counts, batch and layer widths required")
        if (type(r.seed) is not int or not 0 <= r.seed < 2**32 or r.train_env_steps % 100
                or r.eval_every_steps % 100 or r.check_steps not in (128, r.collect_before_updates + 100)
                or not t.batch_size <= r.collect_before_updates < r.train_env_steps
                or t.replay_size < max(r.check_steps, r.collect_before_updates)):
            raise ValueError("Invalid seed, replay, warmup or schedule. Evaluate on 100-step boundaries.")
        for value in (t.policy_learning_rate, t.qf_learning_rate, t.discount, t.tau,
                      self.residual_limit_m, t.target_policy_noise, t.target_policy_noise_clip,
                      t.exploration_sigma):
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError("Invalid numeric training setting")
        if (min(t.policy_learning_rate, t.qf_learning_rate, self.residual_limit_m, t.tau) <= 0
                or max(t.discount, t.tau) > 1 or self.gains.limit_m + self.residual_limit_m > .05
                or self.scene.clearance_mm != 30):
            raise ValueError("Check learning rates, target mixing, PD + residual range or approach height")

    def schedule(self, steps, *, early=False):
        # Separate the reset sequence from replay sampling, evaluation and exploration.
        minimum = self.criteria.hold_steps if early else 100
        draws = np.random.default_rng(self.run.seed).choice(self.start_angles_deg, (steps+minimum-1)//minimum)
        return draws.tolist()

    def resolved(self):
        data = asdict(self)
        return dict(**data, preparation=dict(move=MOVE, hold=HOLD, limits=SETUP_LIMITS),
                    control_hz=20, physics_s=.002, horizon=100, side_rotation_range_rad=0,
                    observation_dim=21, residual_dim=3, updates_per_step=1, eval_exploration=False,
                    sampling="uniform with replacement", optimizer="Adam", checkpoint="inference")


def profile(name, *, short):
    """Validate the exact training inputs without using a checkpoint or old run."""
    if name not in ("phase9", "phase14a"):
        raise ValueError("Use phase9 or phase14a")
    cfg = Experiment.load("configs/initial.yaml")
    early = name == "phase14a"
    extra = yaml.safe_load(Path("configs/phase14.yaml").read_text()) if early else {}
    full = dict(cfg.resolved(), **extra, check=False, effective_steps=cfg.run.train_env_steps)
    expected = load_plan()["models"]["A" if early else "p9"]["config_sha"]
    if sha256(yaml.safe_dump(full, sort_keys=False).encode()).hexdigest() != expected:
        raise ValueError(f"Training configuration differs from the published {name} profile")
    if not short:
        return cfg, full
    # The formal manifests record an older diagnostic length. The short job
    # tests exactly 100 TD3 updates after the same 2,000 warm-up transitions.
    steps = cfg.run.collect_before_updates + 100
    cfg = replace(cfg, run=replace(cfg.run, check_steps=steps))
    return cfg, dict(cfg.resolved(), **extra, check=True, effective_steps=steps)
