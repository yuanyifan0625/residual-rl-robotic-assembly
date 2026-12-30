"""Insertion training contracts. No experiment or weight update required here."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
from gym.spaces import Box
from rlkit.exploration_strategies.gaussian_strategy import GaussianStrategy

from residual_assembly.evaluation.insertion_td3 import rank
from residual_assembly.environments.block_insertion import BlockInsertion
from residual_assembly.evaluation.approach import prepare
from residual_assembly.evaluation.pd import rollout, summarize
from residual_assembly.training.config import Experiment
from residual_assembly.training.insertion import diagnostic, residual_action


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Experiment.load("configs/initial.yaml")

    def test_separate_schedule(self):
        cfg = self.cfg
        self.assertEqual(cfg.start_angles_deg, [0, -30, 30, -45, 45, -55, 55])
        self.assertEqual(cfg.schedule(128), [-55, 0])
        schedule = cfg.schedule(10000)
        self.assertEqual(len(schedule), 100)
        np.random.seed(8)
        np.random.random(20)
        self.assertEqual(cfg.schedule(10000), schedule)
        self.assertEqual(set(schedule), set(cfg.start_angles_deg))
        self.assertTrue(any(a == b for a, b in zip(schedule, schedule[1:])))

    def test_reject_bad_config(self):
        cfg = self.cfg
        for change in (dict(run=replace(cfg.run, device="cpu")),
                       dict(run=replace(cfg.run, eval_every_steps=15)),
                       dict(gains=replace(cfg.gains, kd_s=0)),
                       dict(residual_limit_m=float("nan")), dict(start_angles_deg=[0, 55, 55])):
            with self.assertRaises(ValueError):
                replace(cfg, **change)

    def test_exploration_matches_reference(self):
        strategy = GaussianStrategy(Box(-1., 1., shape=(3,), dtype=np.float32),
                                    max_sigma=.1, min_sigma=.1)
        raw = np.array([.99, -.99, 0.], dtype=np.float32)
        np.random.seed(1)
        expected = strategy.get_action_from_raw_action(raw, t=4500)
        np.random.seed(1)
        actual = residual_action(raw, .1 * np.random.normal(size=3))
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual[:2], [1., -1.])
        with self.assertRaises(ValueError):
            residual_action(raw, [0., np.inf, 0.])

    def test_success_before_return(self):
        self.assertGreater(rank([dict(success=True, return_sum=-3.)]),
                           rank([dict(success=False, return_sum=-1.)]))

    def test_partial_and_diagnostic(self):
        cfg = self.cfg
        env = BlockInsertion(cfg.scene, seed=cfg.run.seed)
        self.addCleanup(env.close)
        pd, _, _, _ = prepare(env, cfg.gains, 55)
        rows, samples = rollout(env, pd, cfg.criteria, steps=1, use_pd=False)
        self.assertIsNone(pd.previous_s)
        self.assertIsNone(summarize(rows, samples, cfg.criteria, complete=False)["success"])
        with self.assertRaises(ValueError):
            summarize(rows, samples, cfg.criteria)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError), diagnostic(env, Path(tmp), "evaluation"):
                residual_action(np.zeros(3), [np.nan, 0, 0])
            with np.load(Path(tmp) / "failure.npz") as failure:
                self.assertEqual(failure["timestep"], 1)
                np.testing.assert_array_equal(failure["qpos"], env.d.qpos)
