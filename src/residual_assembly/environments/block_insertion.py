"""Sawyer block insertion using robosuite's native manipulation control loop."""

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask

from .contacts import sample_contacts
from .sawyer import sawyer_controller
from .scene import Scene


def costs(position, goal, angles, tilt_weight):
    """Johannink et al. Eq. (6), both positive costs in metres."""
    return dict(distance_m=float(np.linalg.norm(goal - position)),
                tilt_m=float(tilt_weight * np.abs(angles).sum()))


class BlockInsertion(ManipulationEnv):
    def __init__(self, scene=None, seed=0):
        self.scene = scene or Scene.load()
        self.samples = []
        self.contact_details = False
        self.settling = False
        super().__init__(
            robots="Sawyer", gripper_types="RethinkGripper", controller_configs=sawyer_controller(),
            seed=seed, initialization_noise=None, hard_reset=False, use_camera_obs=False,
            has_renderer=False, has_offscreen_renderer=False, control_freq=20, horizon=100,
        )

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0]
        robot.init_qpos[-1] = self.scene.wrist_rad
        robot.robot_model.set_base_xpos(robot.robot_model.base_xpos_offset["table"](.8))
        arena = TableArena(table_full_size=(.8, .8, .05),
                           table_offset=(0, 0, self.scene.table_z_mm / 1000))
        arena.set_origin([0, 0, 0])
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[robot.robot_model])
        self.scene.build(self.model.asset, self.model.worldbody)

    def _setup_references(self):
        super()._setup_references()
        self.m, self.d = self.sim.model._model, self.sim.data._data
        self.site = self.robots[0].eef_site_id["right"]

    @property
    def ee(self):
        return self.d.site_xpos[self.site].copy()

    def _update_observables(self, force=False):
        # robosuite 1.5.2 calls this once after each step2 and on forced refresh.
        if not force:
            self.samples.append(sample_contacts(self.m, self.d, details=self.contact_details))
        super()._update_observables(force=force)

    def action_to(self, target):
        """Convert an absolute world-space grip site target (m) to one OSC increment."""
        arm = self.robots[0].part_controllers["right"]
        delta = arm.origin_ori.T @ (target - self.ee)
        return np.r_[np.clip(delta / arm.output_max, -1, 1), 1.]

    def reset(self, *, gap_shift_mm=0., start_shift_mm=0.):
        """Place both pads at the block, then let real contacts settle before step 1."""
        self.fixed_orientation = False
        super().reset()
        robot = self.robots[0]
        arm = robot.part_controllers["right"]
        if arm._goal_update_mode != "achieved":
            arm.reset_goal("achieved")
        if gap_shift_mm:
            # Translate the entrance, leaving the goal and the grasp unchanged.
            for side in ("left", "right"):
                self.d.joint(side + "_x").qpos[0] += gap_shift_mm / 1000
            self.sim.forward()
        gripper = robot.gripper["right"]
        hold = self.ee
        for finger, joint in zip(("left", "right"), gripper.joints, strict=True):
            pad = self.m.geom(gripper.important_geoms[finger + "_fingerpad"][0])
            jid = self.m.joint(joint).id
            axis = self.d.xaxis[jid]
            center = self.d.geom_xpos[pad.id]
            distance = (center - self.scene.start) @ axis
            extent = pad.size[1] + self.scene.insert_mm[1] / 2000
            position = self.d.joint(joint).qpos
            position[0] += np.copysign(extent, distance) - distance
            if not self.m.jnt_range[jid, 0] <= position[0] <= self.m.jnt_range[jid, 1]:
                raise ValueError("Insert width is outside the gripper range")
        gripper.current_action = np.array([1., -1.])
        self.sim.forward()
        self.settling = True
        for _ in range(self.scene.settle_steps):
            super().step(self.action_to(hold))
        if start_shift_mm:
            # Diagnostic pre-positioning is outside the measured episode.
            target = self.ee + [start_shift_mm / 1000, 0, 0]
            for _ in range(24):
                super().step(self.action_to(target))
        self.settling = False
        if not self.grasped:
            raise RuntimeError("Both fingers must hold the insert after settling")
        return self.mark_start()

    def mark_start(self):
        """Rebase the episode clock and measured grasp after physical preparation."""
        self.samples.clear()
        self.timestep = 0
        self.cur_time = 0.
        self.start_time = self.d.time
        self.offset = self.d.body("insert").xpos.copy() - self.ee
        return self.state()

    def begin_control(self):
        """Hold the settled orientation while keeping XYZ relative to measured XYZ."""
        arm = self.robots[0].part_controllers["right"]
        if (self.timestep != 0 or arm.name != "OSC_POSITION" or arm.use_ori
                or arm.input_type != "delta" or arm.input_ref_frame != "base"
                or not np.allclose(arm.output_max, .05) or not np.allclose(arm.output_min, -.05)
                or not np.allclose(self.action_spec, [[-1]*4, [1]*4])):
            raise RuntimeError("Unexpected start time, controller, frame, or scale")
        arm.reset_goal("desired")
        arm.goal_ori = arm.origin_ori.T @ self.d.site_xmat[self.site].reshape(3, 3)
        self.fixed_orientation = True

    @property
    def grasped(self):
        forces = sample_contacts(self.m, self.d)
        return min(forces["left_tip_N"], forces["right_tip_N"]) > 0

    def _post_action(self, action):
        # Synchronize positions and raw sensor readings after integration.
        self.sim.forward()
        if self.settling:
            return 0., False, {}
        reward, done, info = super()._post_action(action)
        info.update(self.last_costs, angles_rad=self.angles, grasped=self.grasped)
        return reward, done, info

    @property
    def angles(self):
        return np.array([self.d.joint(side + "_tilt").qpos[0] for side in ("left", "right")])

    @property
    def depth_mm(self):
        """Signed depth of the rotated bottom-face centre below the nominal rim."""
        insert = self.d.body("insert")
        half_height = self.m.geom("insert").size[2]
        bottom_z = insert.xpos[2] - half_height * insert.xmat.reshape(3, 3)[2, 2]
        rim_z = self.scene.floor_z + self.scene.side_mm[2] / 1000
        return float(1000 * (rim_z - bottom_z))

    def state(self):
        """World positions (m), raw wrist forces (N) and torques (N m) in the FT site frame."""
        state = np.concatenate((
            self.ee, self.d.sensor("gripper0_right_force_ee").data,
            self.d.sensor("gripper0_right_torque_ee").data,
            self.d.body("insert").xpos, self.d.body("left").xpos,
            self.d.body("right").xpos, self.scene.goal,
        )).astype(np.float32)
        if state.shape != (21,) or not np.isfinite(state).all():
            raise ValueError("Invalid insertion observation")
        return state

    def reward(self, action=None):
        self.last_costs = costs(self.d.body("insert").xpos, self.scene.goal,
                                self.angles, self.scene.tilt_cost_m_per_rad)
        return -sum(self.last_costs.values())

    def step(self, action):
        """Take a 4-D OSC action with fixed closing command. Return state, reward, done, info."""
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or action[3] != 1 or not np.all(np.abs(action) <= 1):
            raise ValueError("Expected normalized XYZ and gripper +1")
        if self.fixed_orientation:
            # Desired mode preserves orientation. Rebase translation before each delta.
            arm = self.robots[0].part_controllers["right"]
            arm.goal_pos = arm.world_to_origin_frame(self.ee)
        self.samples.clear()
        _, reward, done, info = super().step(action.copy())
        return self.state(), reward, done, info
