"""Residual-only replay and audited calls to the pinned rlkit TD3 trainer."""

import inspect
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from rlkit.data_management.simple_replay_buffer import SimpleReplayBuffer
from rlkit.torch import pytorch_util as ptu

from residual_assembly.algorithms.td3 import make_trainer
from .target_audit import TargetAudit


def adam_steps(trainer):
    """Read optimizer state. A reported policy loss alone does not imply an actor update."""
    counts = {}
    for name, optimizer in (("actor", trainer.policy_optimizer),
                            ("q1", trainer.qf1_optimizer), ("q2", trainer.qf2_optimizer)):
        steps = {int(optimizer.state[p]["step"].item()) if p in optimizer.state else 0
                 for group in optimizer.param_groups for p in group["params"]}
        if len(steps) != 1:
            raise RuntimeError(f"Inconsistent {name} optimizer steps")
        counts[name] = steps.pop()
    return counts


def validate_networks(trainer):
    pointers = set()
    for net, target in zip(trainer.networks[:3], trainer.networks[3:], strict=True):
        for param, copy in zip(net.parameters(), target.parameters(), strict=True):
            if not torch.equal(param, copy):
                raise RuntimeError("Target differs at initialization")
            for p in (param, copy):
                if p.device != ptu.device or p.dtype != torch.float32 or p.data_ptr() in pointers:
                    raise RuntimeError("Network device, dtype or independence check failed")
                pointers.add(p.data_ptr())


def initialize(cfg):
    if not torch.cuda.is_available():
        raise RuntimeError("Insertion TD3 requires CUDA. Check the Docker GPU reservation.")
    torch.set_num_threads(1)
    random.seed(cfg.run.seed)
    np.random.seed(cfg.run.seed)
    torch.manual_seed(cfg.run.seed)
    torch.cuda.manual_seed_all(cfg.run.seed)
    ptu.set_gpu_mode(True, 0)
    trainer = make_trainer(21, 3, **cfg.td3.trainer_options())
    validate_networks(trainer)
    update = trainer.train_from_torch
    revision = Path("/opt/rlkit.sha").read_text().strip()
    source = inspect.getsourcefile(update)
    if revision != os.environ["RLKIT_COMMIT"] or source != "/opt/rlkit/rlkit/torch/td3/td3.py":
        raise RuntimeError("Unexpected rlkit source")
    rates = [group["lr"] for opt in (trainer.policy_optimizer, trainer.qf1_optimizer,
                                     trainer.qf2_optimizer) for group in opt.param_groups]
    if rates != [cfg.td3.policy_learning_rate, cfg.td3.qf_learning_rate, cfg.td3.qf_learning_rate]:
        raise RuntimeError("Actor or Critic optimizer differs from the resolved configuration")
    lines = [f"rlkit {revision}  {source}:{inspect.getsourcelines(update)[1]}",
             f"{torch.cuda.get_device_name(0)}  {ptu.device}  torch {torch.__version__}",
             f"Adam rates (Actor, Q1, Q2) {rates}"]
    for name in ("policy", "qf1", "qf2", "target_policy", "target_qf1", "target_qf2"):
        net = getattr(trainer, name)
        widths = [net.input_size, *(layer.out_features for layer in net.fcs), net.output_size]
        lines.append(f"{name:14} " + " -> ".join(map(str, widths)))
    return trainer, "\n".join(lines) + "\n"


def weights(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach()


class Learner:
    def __init__(self, cfg, trainer, out, *, training_score=None):
        self.cfg, self.trainer, self.out = cfg, trainer, out
        self.training_score = training_score
        validate_networks(trainer)
        self.initial = [weights(n) for n in trainer.networks]
        self.replay = SimpleReplayBuffer(cfg.td3.replay_size, 21, 3, {})
        self.steps = 0
        self.examples = []
        self.counts = adam_steps(trainer)
        self.early = getattr(training_score, "terminate", False)
        self.truncations = []
        self.terminals = []
        self.terminal_batch = None
        self.on_step = None
        self.last = {}

    def observe(self, before, action, after, row):
        """The environment executes PD + residual. Replay sees only the clipped unit residual."""
        replay = self.replay
        index = replay._top
        self.last = dict(step=self.steps + 1, before=before.tolist(), action=action.tolist(),
                         after=after.tolist(), reward=float(row["reward"]))
        for vector, width in ((before, 21), (action, 3), (after, 21)):
            if vector.shape != (width,) or not np.isfinite(vector).all():
                raise ValueError("Invalid transition")
        reward = self.training_score(row) if self.training_score else row["reward"]
        expected = self.early and self.training_score.confirmed == row["step"]
        if not np.isfinite(reward) or row["terminated"] != expected:
            raise ValueError("Invalid reward or unexpected terminal")
        if row["truncated"] != (row["step"] == 100 and not expected):
            raise ValueError("Wrong episode boundary")
        if row["step"] == 1 and any(row["d_m_"+a] != 0 for a in "xyz"):
            raise ValueError("PD history leaked through reset")
        raw, noise = (np.array([row[k+"_"+a] for a in "xyz"]) for k in ("actor", "noise"))
        np.testing.assert_array_equal(action, np.clip(raw + noise, -1., 1.))
        pd, cmd = (np.array([row[k+"_"+a] for a in "xyz"]) for k in ("pd_m", "cmd_m"))
        np.testing.assert_allclose(cmd, pd + action * self.cfg.residual_limit_m, atol=1e-12, rtol=0.)
        replay.add_sample(observation=before, action=action, reward=reward,
                          next_observation=after, terminal=row["terminated"], env_info={})
        for stored, expected in ((replay._observations, before), (replay._actions, action),
                                 (replay._next_obs, after)):
            np.testing.assert_array_equal(stored[index], expected)
        if replay._terminals[index, 0] != row["terminated"] or replay._rewards[index, 0] != reward:
            raise AssertionError("Replay reward or bootstrap mismatch")
        self.steps += 1
        if row["terminated"]:
            self.terminals.append(self.steps)
        if row["truncated"]:
            self.truncations.append(self.steps)
        row.update(env_steps=self.steps, replay_index=index, actor_loss=None, q1_loss=None, q2_loss=None)
        if self.steps <= self.cfg.run.collect_before_updates + 1:
            self.examples.append(dict(step=self.steps, actor=raw.tolist(), noise=noise.tolist(),
                                      pd_m=pd.tolist(), cmd_m=cmd.tolist(),
                                      osc=[row["osc_"+a] for a in "xyz"] + [row["grip"]],
                                      truncated=row["truncated"]))
            if self.training_score:
                self.examples[-1].update(base_reward=row["reward"], training_reward=reward)
                if "first_success_bonus" in row:
                    self.examples[-1]["first_success_bonus"] = row["first_success_bonus"]
        if self.steps > self.cfg.run.collect_before_updates:
            self.update(row)
        row.update({k+"_updates": v for k, v in self.counts.items()})
        if self.on_step is not None:
            self.on_step(self.steps)

    def save_example(self, sample, batch):
        """Locate an actual row in the first minibatch, without another random draw."""
        for i, action in enumerate(sample["actions"]):
            matches = np.flatnonzero((self.replay._actions[:self.steps] == action).all(axis=1))
            if len(matches) == 1:
                item = self.examples[matches.item()]
                if self.training_score:
                    item.update(cuda_reward=batch["rewards"][i, 0].item(),
                                reward_shape=list(batch["rewards"].shape), device=str(batch["rewards"].device))
                if not np.allclose(action, item["osc"][:3]):
                    example = dict(**item, update_at_step=self.steps, batch_index=i,
                                   **{k: v[i].tolist() for k, v in sample.items()})
                    (self.out / "transition.json").write_text(json.dumps(example, indent=2, allow_nan=False))
                    self.examples.clear()
                    return
        raise AssertionError("No distinct replay example in first minibatch")

    def update(self, row):
        trainer = self.trainer
        size = self.cfg.td3.batch_size
        sample = self.replay.random_batch(size)
        batch = {}
        for name, width in (("observations", 21), ("next_observations", 21),
                            ("actions", 3), ("rewards", 1), ("terminals", 1)):
            array = sample[name]
            if array.shape != (size, width) or not np.isfinite(array).all():
                raise ValueError(f"Invalid batch field {name}")
            batch[name] = torch.as_tensor(array, device=ptu.device, dtype=torch.float32)
        if self.examples:
            self.save_example(sample, batch)
        trainer.end_epoch(self.steps)
        first = self.steps == self.cfg.run.collect_before_updates + 1
        terminal = self.early and self.terminal_batch is None and sample["terminals"].any()
        if "first_success_bonus" in row and (first or terminal):
            audit = TargetAudit()
            audit.update(trainer, batch, observe_loss=True)
            if first:
                audit.write(self.out / "first_batch.npz")
            if terminal:
                self.terminal_batch = self.steps
                audit.write(self.out / "terminal_batch.npz")
        else:
            trainer.train_from_torch(batch)
        stats = trainer.get_diagnostics()
        if not all(np.isfinite(v) for v in stats.values()):
            raise FloatingPointError("Nonfinite TD3 statistics")
        counts = adam_steps(trainer)
        updates = self.steps - self.cfg.run.collect_before_updates
        expected_actor = 1 + (updates - 1) // self.cfg.td3.policy_and_target_update_period
        if counts != dict(actor=expected_actor, q1=updates, q2=updates):
            raise RuntimeError(f"Unexpected Adam steps {counts}")
        row.update(q1_loss=float(stats["QF1 Loss"]), q2_loss=float(stats["QF2 Loss"]))
        if counts["actor"] > self.counts["actor"]:
            row["actor_loss"] = float(stats["Policy Loss"])
        self.counts = counts
        for net in trainer.networks[:3]:
            for p in net.parameters():
                if p.grad is None or p.grad.device != ptu.device or not torch.isfinite(p.grad).all():
                    raise FloatingPointError("Missing, nonfinite or misplaced gradient")
        if not all(torch.isfinite(weights(n)).all() for n in trainer.networks):
            raise FloatingPointError("Nonfinite network parameters")

    def verify(self, steps):
        if self.early:
            if self.terminal_batch is None or not self.terminals or self.steps != steps:
                raise AssertionError("Missing natural terminal sample or training steps")
            actual = np.flatnonzero(self.replay._terminals[:steps, 0])+1
            np.testing.assert_array_equal(actual, self.terminals)
        elif self.steps != steps or self.truncations != list(range(100, steps + 1, 100)):
            raise AssertionError("Wrong step or time limit count")
        if self.replay.num_steps_can_sample() != min(steps, self.cfg.td3.replay_size):
            raise AssertionError("Replay size mismatch")
        for old, net in zip(self.initial, self.trainer.networks, strict=True):
            if torch.equal(old, weights(net)):
                raise AssertionError("Network weights stayed constant")
        return dict(steps=steps, updates=self.counts, truncations=self.truncations,
                    replay_size=self.replay.num_steps_can_sample(), all_six_changed=True,
                    **(dict(terminals=self.terminals, terminal_batch=self.terminal_batch) if self.early else {}))
