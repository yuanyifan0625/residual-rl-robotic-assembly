"""Guard event ordering, global steps, evaluation clocks and registered boundaries."""

from concurrent.futures import Future
from contextlib import ExitStack
import unittest

from residual_assembly.training.first_success import FirstSuccess
from residual_assembly.training.panels import Panels
from residual_assembly.training.config import profile
from residual_assembly.training.phase14 import verify_episode


def roll(n, valid, bonus=.15):
    score = FirstSuccess(bonus, 5, terminate=True)
    rows = []
    for i in range(1, n+1):
        row = dict(step=i, time_s=i/20, reward=-.003, terminated=False, truncated=i == 100,
                   failed="" if i in valid else "off_target", error_mm=5. if i in valid else 5.001,
                   depth_mm=15., grasped=True, between=True, left_deg=5., right_deg=0.,
                   left_shift_mm=5., right_shift_mm=0., env_steps=i, replay_index=i-1)
        score(row)
        rows.append(row)
    return rows


class TerminationTests(unittest.TestCase):
    def setUp(self):
        self.cfg, _ = profile("phase14a", short=True)

    def test_zero_bonus_and_last_step_success(self):
        for n in (5, 26, 100):
            for bonus in (0., .15):
                trace = roll(n, range(n-4, n+1), bonus)
                self.assertEqual(verify_episode(trace, self.cfg, 0, 2100, bonus), "success")
                self.assertFalse(trace[-1]["truncated"])
                self.assertTrue(trace[-1]["terminated"])
                self.assertEqual(sum(x["first_success_bonus"] for x in trace), bonus)

    def test_timeout_partial_and_reset(self):
        self.assertEqual(verify_episode(roll(100, range(97, 101)), self.cfg, 0, 100, .15), "timeout")
        self.assertEqual(verify_episode(roll(9, {1, 2, 3, 4, 6, 7, 8, 9}), self.cfg, 0, 9, .15), "partial")
        score = FirstSuccess(0., 5, terminate=True)
        for row in roll(4, range(1, 5))*2:
            score(row)
            self.assertFalse(row["terminated"])

    def test_cannot_continue_past_success(self):
        with self.assertRaises(ValueError):
            verify_episode(roll(6, range(1, 6)), self.cfg, 0, 6, .15)

    def test_schedule_prefix_and_capacity(self):
        seq = self.cfg.schedule(500000, early=True)
        self.assertEqual(len(seq), 100000)
        self.assertEqual(seq[:5000], self.cfg.schedule(500000))

    def test_worker_failure_and_wrong_panel_not_published(self):
        published = []
        runner = Panels(ExitStack(), self.cfg, None, None, None, 2100, False,
                        lambda step, rows: published.append(step))
        bad = Future()
        bad.set_exception(ValueError("bad checkpoint"))
        runner.pending.append((0, bad))
        with self.assertRaises(ValueError):
            runner.collect()
        for step in (0, 1000):
            with self.assertRaises(ValueError):
                runner.accept(step, [])
        self.assertEqual(published, [])
