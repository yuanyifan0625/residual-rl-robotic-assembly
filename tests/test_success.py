"""Edge cases for the independent, end-of-episode held-insertion score."""

import unittest

from residual_assembly.evaluation.success import Criteria, between
from residual_assembly.environments.block_insertion import BlockInsertion


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.criteria = Criteria()
        self.rows = [dict(time_s=i/20, grasped=True, between=True, depth_mm=15, error_mm=5,
                          left_deg=-5, right_deg=5, left_shift_mm=5, right_shift_mm=5)
                     for i in range(1, 101)]

    def test_limits_and_final_window(self):
        self.assertEqual(self.criteria.score(self.rows),
                         dict(success=True, failure_reasons="", first_stable_s=.05))
        self.rows[95].update(grasped=False, depth_mm=0)
        score = self.criteria.score(self.rows)
        self.assertFalse(score["success"])
        self.assertEqual(score["first_stable_s"], .05)
        self.assertEqual(score["failure_reasons"], "lost_grip|shallow")
        self.assertTrue(self.criteria.score(self.rows + [self.rows[0]])["success"])

    def test_hover_shift_tilt_and_loss(self):
        for field, value in (("depth_mm", -1), ("left_shift_mm", 6), ("right_deg", -6),
                             ("grasped", False), ("between", False), ("error_mm", 6)):
            with self.subTest(field=field):
                rows = [dict(row, **{field: value}) for row in self.rows]
                self.assertFalse(self.criteria.score(rows)["success"])
                self.assertIsNone(self.criteria.score(rows)["first_stable_s"])

    def test_inside_actual_gap(self):
        env = BlockInsertion()
        self.addCleanup(env.close)
        env.reset()
        q = env.d.joint("insert_free").qpos
        for dx, dy, expected in ((0, 0, True), (-.012, 0, False), (.012, 0, False), (0, .02, False)):
            q[:3] = env.scene.goal + [dx, dy, 0]
            q[3:] = [1, 0, 0, 0]
            env.sim.forward()
            self.assertEqual(between(env), expected)
