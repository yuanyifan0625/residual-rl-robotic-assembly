"""Compile the exact same geometry without the robot for fast physics checks."""

import unittest
from dataclasses import replace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from residual_assembly.environments.scene import Scene
from residual_assembly.environments.contacts import sample_contacts


def compile_scene(scene):
    xml = ET.fromstring('<mujoco><option cone="elliptic" impratio="20"/><asset/><worldbody/></mujoco>')
    scene.build(xml.find("asset"), xml.find("worldbody"))
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


class GeometryTests(unittest.TestCase):
    def test_config_rejects_invalid_values(self):
        for changes in (dict(gap_mm=np.nan), dict(side_mm=[20, 30]), dict(settle_steps=0)):
            with self.assertRaises(ValueError):
                replace(Scene.load(), **changes)

    def test_drop_contacts(self):
        # Short free drop isolates the bevel from the robot and gripper.
        for offset, side in ((0, None), (-.006, "left"), (.006, "right")):
            peaks = []
            for friction in (.6, .2):
                m, d = compile_scene(replace(Scene.load(), friction=friction))
                d.joint("insert_free").qpos[0] += offset
                rows = []
                for _ in range(70):
                    mj.mj_step(m, d)
                    rows.append(sample_contacts(m, d))
                hits = [r for r in rows if r["left_N"] + r["right_N"] > 0]
                if side is None:
                    self.assertFalse(hits)
                    continue
                self.assertGreater(hits[0][side + "_N"], 0)
                self.assertGreater(abs(d.joint(side + "_x").qpos[0]), 1e-5)
                peaks.append(max(r[side + "_N"] for r in hits))
            if side:
                self.assertGreater(abs(peaks[1] - peaks[0]), .01)

    def test_first_load_on_bevel_or_top(self):
        for bevel, offset, normal_z in ((3, .005, np.sqrt(.5)), (3, .007, 1.), (0, .005, 1.)):
            m, d = compile_scene(replace(Scene.load(), chamfer_mm=bevel))
            d.joint("insert_free").qpos[0] += offset
            for _ in range(70):
                mj.mj_step(m, d)
                sample = sample_contacts(m, d)
                if sample["right_N"] > 0:
                    self.assertAlmostEqual(sample["right_abs_nz"], normal_z, places=4)
                    break
            else:
                self.fail("No load on right block")

    def test_matched_side_meshes(self):
        for bevel in (-1, 20):
            with self.assertRaises(ValueError):
                compile_scene(replace(Scene.load(), chamfer_mm=bevel))
        for bevel, mass in ((0, .019800), (3, .019719)):
            m, d = compile_scene(replace(Scene.load(), chamfer_mm=bevel))
            for name in ("left", "right"):
                body = m.body(name)
                self.assertAlmostEqual(body.mass[0], mass, places=8)
                self.assertTrue(np.all(body.inertia > 0))
                mesh = m.mesh(name)
                start = mesh.vertadr[0]
                vertices = m.mesh_vert[start:start + mesh.vertnum[0]]
                self.assertEqual(len(vertices), 10 if bevel else 8)
                world = vertices @ d.geom(name).xmat.reshape(3, 3).T
                np.testing.assert_allclose(np.ptp(world, axis=0), [.020, .030, .055], atol=1e-8)
                if not bevel:
                    np.testing.assert_allclose(body.ipos, 0, atol=1e-9)
                    np.testing.assert_allclose(np.sort(body.inertia),
                                               mass / 12 * np.array([.0013, .003425, .003925]), rtol=1e-6)
            np.testing.assert_allclose(m.body("left").ipos, [-1, 1, 1] * m.body("right").ipos, atol=1e-9)
            np.testing.assert_allclose(m.body("left").inertia, m.body("right").inertia, rtol=1e-6)

    def test_nominal_dimensions(self):
        scene = Scene.load()
        m, d = compile_scene(scene)
        np.testing.assert_allclose(m.geom("insert").size * 1000, [8, 10, 35])
        np.testing.assert_allclose(scene.start - scene.goal, [0, 0, .05])
        self.assertAlmostEqual(scene.start[2] - .035 - scene.floor_z - .055, .030)
        self.assertAlmostEqual(scene.goal[2] - .035 - scene.floor_z - .055, -.020)
        self.assertAlmostEqual(d.body("right").xpos[0] - d.body("left").xpos[0], .042)
        for name in ("left", "right", "insert"):
            body, geom = m.body(name), m.geom(name)
            volume = 16 * 20 * 70 if name == "insert" else (20 * 55 - 3**2 / 2) * 30
            self.assertAlmostEqual(body.mass[0], 600 * volume * 1e-9, places=8)
            self.assertTrue(np.all(body.inertia > 0))
            self.assertEqual(geom.contype[0] & geom.conaffinity[0], 1)
            self.assertAlmostEqual(geom.friction[0], .6)

    def test_support_and_mobility(self):
        scene = Scene.load()
        m, d = compile_scene(scene)
        # Park the free insert away from the pair for five seconds.
        d.joint("insert_free").qpos[0] += .09
        initial = d.xpos.copy()
        mj.mj_step(m, d, nstep=2500)
        for name, sign in (("left", -1), ("right", 1)):
            body = m.body(name)
            self.assertEqual(body.dofnum[0], 3)
            self.assertLess(np.linalg.norm(d.xpos[body.id] - initial[body.id]), .0001)
            self.assertLess(abs(d.joint(name + "_tilt").qpos[0]), .001)
            # A fixed bottom-center pivot would sink 0.998 mm at 0.1 rad.
            tilt = d.joint(name + "_tilt")
            tilt.qpos[0] = sign * .1
            mj.mj_forward(m, d)
            corners = [d.xpos[body.id] + d.xmat[body.id].reshape(3, 3) @ [x, 0, -.0275]
                       for x in (-.01, .01)]
            self.assertAlmostEqual(min(p[2] for p in corners), scene.floor_z, places=7)
            tilt.qpos[0] = 0
        d.qfrc_applied[:2] = .15
        mj.mj_step(m, d, nstep=15)
        for axis in ("x", "y"):
            self.assertGreater(d.joint("left_" + axis).qpos[0], .00005)
