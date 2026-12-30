"""Integration checks for robosuite reset, the 21-vector and post-step reward."""

import unittest

import numpy as np

from residual_assembly.environments.block_insertion import BlockInsertion, costs


class InsertionTests(unittest.TestCase):
    def test_equation_six(self):
        for angles in ((.1, 0), (0, -.1), (-.04, .06)):
            terms = costs(np.array([.01, 0, 0]), np.zeros(3), angles, .05)
            self.assertAlmostEqual(-sum(terms.values()), -.015)
        self.assertEqual(sum(costs(np.zeros(3), np.zeros(3), [0, 0], .05).values()), 0.)

    def test_reset_and_measurements(self):
        env = BlockInsertion()
        self.addCleanup(env.close)
        first = env.reset()
        robot, m, d = env.robots[0], env.m, env.d
        self.assertEqual(len(robot._ref_joint_pos_indexes), 7)
        self.assertEqual(env.action_dim, 4)
        self.assertEqual(robot.part_controllers["right"].name, "OSC_POSITION")
        np.testing.assert_allclose(d.xaxis[m.joint("gripper0_right_l_finger_joint").id],
                                   [0, -1, 0], atol=1e-4)
        self.assertEqual(first.shape, (21,))
        self.assertEqual(first.dtype, np.float32)
        self.assertAlmostEqual(m.body("insert").mass[0], .01344)
        self.assertEqual(m.body("insert").dofnum[0], 6)
        self.assertTrue(env.grasped)
        baseline = np.r_[d.qpos, d.qvel]
        for _ in range(3):
            state, reward, done, info = env.step([.01, 0, -.1, 1])
            self.assertEqual(len(env.samples), 25)
            self.assertAlmostEqual(d.time - env.start_time, .05)
            self.assertFalse(done)
            self.assertTrue(info["grasped"])
            np.testing.assert_allclose(state[:3], env.ee, atol=1e-7)
            np.testing.assert_allclose(state[3:6], d.sensor("gripper0_right_force_ee").data)
            np.testing.assert_allclose(state[6:9], d.sensor("gripper0_right_torque_ee").data)
            for idx, name in enumerate(("insert", "left", "right")):
                np.testing.assert_allclose(state[9 + 3*idx:12 + 3*idx], d.body(name).xpos)
            np.testing.assert_array_equal(state[18:], first[18:])
            self.assertAlmostEqual(reward, -np.linalg.norm(state[9:12] - state[18:])
                                   - .05 * np.abs(env.angles).sum(), places=6)
            np.testing.assert_array_equal(env.reset(), first)
            np.testing.assert_array_equal(np.r_[d.qpos, d.qvel], baseline)
            self.assertEqual(env.timestep, 0)
        with self.assertRaises(ValueError):
            env.step([0, 0, 0, 0])

        # Rotate the free insert around its centre without advancing physics.
        insert = d.joint("insert_free").qpos
        insert[:3] = env.scene.goal
        for angle in (0, np.pi / 6):
            insert[3:] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
            env.sim.forward()
            self.assertAlmostEqual(env.depth_mm, 20 - 35 * (1 - np.cos(angle)))
