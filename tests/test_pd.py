"""Numerical contract of the outer loop and its OSC adapter."""

import unittest
from dataclasses import replace

import numpy as np

from residual_assembly.controllers.pd import CartesianPD, Gains
from residual_assembly.environments.block_insertion import BlockInsertion
from residual_assembly.evaluation.pd import CASES, rollout, start
from residual_assembly.evaluation.success import Criteria


class ControlTests(unittest.TestCase):
    def test_rollout_metrics_and_reset(self):
        env = BlockInsertion()
        self.addCleanup(env.close)
        gains = Gains.load()
        pd, home = start(env, gains, CASES[0])

        def relative_m():
            return env.d.site_xmat[env.site].reshape(3, 3).T @ (
                env.d.body("insert").xpos - env.ee)

        initial = relative_m()
        rows, contacts = rollout(env, pd, Criteria())
        self.assertEqual((len(rows), len(contacts)), (100, 2500))
        self.assertAlmostEqual(contacts[0]["time_s"], 0)
        self.assertAlmostEqual(contacts[-1]["time_s"], 4.998)
        self.assertAlmostEqual(rows[-1]["time_s"], 5)
        self.assertAlmostEqual(rows[-1]["slip_mm"], np.linalg.norm(relative_m() - initial)*1000)
        self.assertEqual(home, start(env, gains, CASES[0])[1])

    def test_sign_units_sampling_and_reset(self):
        pd = CartesianPD(Gains.load())
        pd.reset([0, 0, .1], [0, 0, .1])
        x = np.array([0., 0., .011])
        first = pd.command(x, 1.)
        x[2] = .010
        second = pd.command(x, 1.05)
        np.testing.assert_allclose(first.d_m, 0)
        np.testing.assert_allclose(second.velocity_m_s, [0, 0, -.020])
        np.testing.assert_allclose(second.dx_m, [0, 0, -.0048])
        with self.assertRaises(ValueError):
            pd.command(x, 1.05)
        pd.reset(np.zeros(3), np.zeros(3))
        np.testing.assert_array_equal(pd.command(x, 0).d_m, np.zeros(3))
        with self.assertRaises(ValueError):
            pd.command([0, 0, np.nan], 1.)

    def test_p_limit(self):
        pd = CartesianPD(replace(Gains.load(), kd_s=0))
        pd.reset(np.zeros(3), np.zeros(3))
        pd.command(np.zeros(3), 0)
        step = pd.command([.04, -.05, .01], .1)
        np.testing.assert_allclose(step.dx_m, [-.01, .01, -.005])

    def test_osc_reset_and_target(self):
        env = BlockInsertion()
        self.addCleanup(env.close)
        initial = env.reset()
        for _ in range(2):
            env.begin_control()
            arm = env.robots[0].part_controllers["right"]
            ori = arm.goal_ori.copy()
            for dx in ([.004, 0, -.01], [0, .001, -.005]):
                target = env.ee + dx
                action = env.action_to(target)
                np.testing.assert_allclose(action, np.r_[np.asarray(dx) / .05, 1])
                env.step(action)
                np.testing.assert_allclose(arm.goal_ori, ori, atol=1e-9)
                np.testing.assert_allclose(arm.origin_pos + arm.origin_ori @ arm.goal_pos,
                                           target, atol=1e-7)
            np.testing.assert_array_equal(env.reset(), initial)
