"""Step-clock evaluation of immutable snapshots, with a single optional CUDA worker."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time

import torch
from rlkit.torch import pytorch_util as ptu

from residual_assembly.environments.block_insertion import BlockInsertion
from residual_assembly.evaluation.insertion_td3 import evaluate
from .checkpoints import frozen_actor, save


def _init(cfg):
    global _env
    torch.set_num_threads(1)
    ptu.set_gpu_mode(True, 0)
    _env = BlockInsertion(cfg.scene, seed=cfg.run.seed)


def worker_panel(cfg, out, step, label):
    actor = frozen_actor(out/f"checkpoints/step_{step:05d}.pt", step, cfg)
    return evaluate(_env, cfg, actor, out, step, label=label, dual=True)


class Panels:
    """Parent publishes ordered, complete panels only. At most two snapshots in flight."""

    def __init__(self, stack, cfg, trainer, env, out, total, background, publish):
        self.cfg, self.trainer, self.env = cfg, trainer, env
        self.out, self.total, self.publish = out, total, publish
        self.pending = deque()
        self.latest = -1
        self.wait_s = 0.
        self.clock = {}
        self.started = time.monotonic()
        self.pool = None
        if background:
            self.pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                initializer=_init, initargs=(cfg,)))

    def accept(self, step, panel):
        expected = min(self.latest+self.cfg.run.eval_every_steps, self.total) if self.latest >= 0 else 0
        if (step != expected or [r["angle_deg"] for r in panel] != self.cfg.start_angles_deg
                or any(r["env_steps"] != step or not r["complete"] for r in panel)):
            raise ValueError("Missing, duplicate or out-of-order evaluation")
        self.publish(step, panel)
        self.latest = step

    def collect(self, *, drain=False):
        while self.pending and (drain or self.pending[0][1].done() or len(self.pending) >= 2):
            step, future = self.pending.popleft()
            start = time.monotonic()
            panel = future.result(timeout=600)
            self.wait_s += time.monotonic()-start
            self.accept(step, panel)

    def __call__(self, step):
        if step != self.total and step % self.cfg.run.eval_every_steps:
            return
        self.collect()
        self.clock[step] = time.monotonic()-self.started
        label = "step0" if step == 0 else "final" if step == self.total else None
        save(self.trainer, step, self.out/f"checkpoints/step_{step:05d}.pt")
        if self.pool:
            self.pending.append((step, self.pool.submit(worker_panel, self.cfg, self.out, step, label)))
        else:
            self.accept(step, evaluate(self.env, self.cfg, self.trainer.policy, self.out, step,
                                       label=label, dual=True))
