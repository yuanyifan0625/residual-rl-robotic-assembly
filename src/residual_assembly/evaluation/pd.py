"""Shared insertion rollout and metrics. Learning is injected through step callbacks."""

import csv
from dataclasses import asdict, dataclass

import numpy as np

from residual_assembly.controllers.pd import CartesianPD, Command
from residual_assembly.evaluation.success import SIDES, between


def local_grip(env):
    """Insert centre relative to the moving grip site in its own frame, mm."""
    return 1000 * env.d.site_xmat[env.site].reshape(3, 3).T @ (
        env.d.body("insert").xpos - env.ee)


def local_rotation(env):
    return env.d.site_xmat[env.site].reshape(3, 3).T @ env.d.body("insert").xmat.reshape(3, 3)



@dataclass(frozen=True)
class Scenario:
    name: str
    gap_shift_mm: float = 0.
    start_shift_mm: float = 0.


CASES = (Scenario("center"),
         *(Scenario(f"start{x:+d}", start_shift_mm=x) for x in (-6, 6)),
         *(Scenario(f"gap{x:+d}", gap_shift_mm=x) for x in (-4, 4, -6, 6)))


def start(env, gains, case):
    state = env.reset(gap_shift_mm=case.gap_shift_mm, start_shift_mm=case.start_shift_mm)
    return initialize(env, gains, case, state)


def initialize(env, gains, case, state):
    env.begin_control()
    arm = env.robots[0].part_controllers["right"]
    controller = CartesianPD(gains)
    controller.reset(env.scene.goal, env.offset)
    initial = dict(case=asdict(case), seed=env.seed, state=state.tolist(),
                   qpos=env.d.qpos.tolist(), qvel=env.d.qvel.tolist(),
                   offset_m=env.offset.tolist(), ee_goal_m=controller.goal_m.tolist(),
                   clock_s=env.start_time, arm=arm.name, frame=arm.input_ref_frame,
                   action_range=np.asarray(env.action_spec).tolist(), scale_m=arm.output_max.tolist(),
                   origin_ori=arm.origin_ori.tolist(), orientation_goal=arm.goal_ori.tolist(),
                   kp_inner=arm.kp.tolist(), kd_inner=arm.kd.tolist(),
                   ft_site_to_world=env.d.site("gripper0_right_ft_frame").xmat.reshape(3, 3).tolist())
    return controller, initial


def control_step(env, controller, residual_m=0., *, use_pd=True):
    """Take exactly one sample of the outer loop and apply a normalized XYZ+grip action."""
    if use_pd:
        command = controller.command(env.ee, env.d.time - env.start_time)
    else:
        # Bypass the outer controller completely. OSC and the closed grasp are unchanged.
        command = Command(env.ee, 0., *(np.zeros(3) for _ in range(5)))
    target = env.ee + (command.dx_m + residual_m)
    action = env.action_to(target)
    state, reward, done, info = env.step(action)
    if not np.isfinite(reward) or len(env.samples) != 25 or done != (env.timestep == env.horizon):
        raise RuntimeError("Invalid control transition")
    arm = env.robots[0].part_controllers["right"]
    np.testing.assert_allclose(arm.origin_pos + arm.origin_ori @ arm.goal_pos, target, atol=1e-7)
    return command, action, state, reward, info


def angle_deg(rotation):
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))


def vector_fields(prefix, vector):
    return dict(zip((prefix + "_" + axis for axis in "xyz"), vector, strict=True))


def rollout(env, controller, criteria, frame=None, *, reference_shifts_mm=None,
            correction=None, hover_steps=0, steps=None, use_pd=True, on_transition=None):
    """Rows pair a pre-action PD sample with post-action state and substep loads."""
    sides = {s: env.d.body(s).xpos.copy() for s in SIDES}
    grip, rotation = local_grip(env), local_rotation(env)
    ori = env.d.site_xmat[env.site].reshape(3, 3).copy()
    arm = env.robots[0].part_controllers["right"]
    rows, contacts = [], []
    start_z, goal_z = env.ee[2], controller.goal_m[2]
    length = env.horizon if steps is None else steps
    if not 0 < length <= env.horizon:
        raise ValueError("Invalid rollout length")
    for step in range(1, length + 1):
        if hover_steps:
            controller.goal_m[2] = start_z if step <= hover_steps else goal_z
        if reference_shifts_mm is not None:
            # Change only the position reference. Resetting here would erase D history.
            shift = reference_shifts_mm[step - 1]
            controller.goal_m = (env.scene.goal + [shift / 1000, 0, 0]) - env.offset
        ee = env.ee
        before = env.state()
        residual = np.zeros(3) if correction is None else correction(before)
        c, action, state, reward, info = control_step(env, controller, residual, use_pd=use_pd)
        cmd = c.dx_m + residual
        np.testing.assert_allclose(arm.origin_ori @ arm.goal_ori, ori, atol=1e-8)
        for sample in env.samples:
            contacts.append(dict(sample, step=step, time_s=sample["time_s"] - env.start_time))
        row = dict(step=step, time_s=env.d.time - env.start_time, dt_s=c.dt_s,
                   grip=action[3], reward=reward, distance_m=info["distance_m"], tilt_m=info["tilt_m"],
                   error_mm=1000*info["distance_m"], depth_mm=env.depth_mm,
                   grasped=info["grasped"], between=between(env),
                   slip_mm=np.linalg.norm(local_grip(env) - grip),
                   rotation_deg=angle_deg(rotation.T @ local_rotation(env)),
                   ee_drift_deg=angle_deg(ori.T @ env.d.site_xmat[env.site].reshape(3, 3)),
                   saturated=bool(np.any(np.abs(c.p_m + c.d_m) > controller.gains.limit_m)))
        for label, values in (("previous_m", c.previous_m), ("pre_m", ee), ("error_m", c.error_m),
                              ("velocity_m_s", c.velocity_m_s), ("p_m", c.p_m), ("d_m", c.d_m),
                              ("cmd_m", cmd), ("osc", action[:3]), ("actual_m", env.ee - ee)):
            row.update(vector_fields(label, values))
        for label, values in zip(("ee_m", "force_N", "torque_Nm", "insert_m", "left_m",
                                  "right_m", "goal_m"), state.reshape(7, 3), strict=True):
            row.update(vector_fields(label, values.astype(float)))
        for i, side in enumerate(SIDES):
            delta = env.d.body(side).xpos - sides[side]
            row[side + "_shift_mm"] = 1000 * np.linalg.norm(delta[:2])
            row[side + "_deg"] = np.degrees(env.angles[i])
            row[side + "_N"] = max(s[side + "_N"] for s in env.samples)
        if reference_shifts_mm is not None:
            row.update(reference_shift_mm=shift, ee_goal_x_m=controller.goal_m[0])
        if correction is not None:
            row.update(vector_fields("pd_m", c.dx_m))
            row.update(vector_fields("residual_m", residual))
            row.update(ee_goal_z_m=controller.goal_m[2], osc_at_limit=bool(np.any(abs(action[:3]) >= 1)),
                       cmd_angle_deg=np.degrees(np.arctan2(cmd[0], -cmd[2])))
        if not np.isfinite(list(row.values())).all():
            raise ValueError("Nonfinite trace")
        row["failed"] = "|".join(criteria.failures(row))
        if on_transition is not None:
            # BlockInsertion currently ends only at its fixed time limit.
            on_transition(before, state, row, terminated=False, truncated=env.timestep == env.horizon)
        rows.append(row)
        if frame:
            frame()
        # The observer records the terminal transition before any reset.
        if row.get("terminated"):
            break
    return rows, contacts


def summarize(rows, contacts, criteria, *, complete=True):
    first = next((c for c in contacts if c["left_N"] or c["right_N"]), None)
    # Detailed logs preserve solver order even if both sides load in one substep.
    pair = None
    if first:
        pair = first.get("first_side") or ("left" if first["left_N"] else "right")
    last = rows[-1]
    # Settling: remain inside the position band until the end, for at least five samples.
    outside = [i for i, r in enumerate(rows) if r["error_mm"] > criteria.max_error_mm]
    enter = 1 + max(outside, default=-1)
    settled = rows[enter]["time_s"] if len(rows) - enter >= criteria.hold_steps else None
    z = np.array([r["insert_m_z"] - r["goal_m_z"] for r in rows]) * 1000
    signs = np.sign(z[np.abs(z) > .1])
    score = criteria.score(rows) if complete else dict(success=None, failure_reasons="partial",
                                                       first_stable_s=None)
    stats = dict(**score, return_sum=sum(r["reward"] for r in rows),
                 error_mm=last["error_mm"], depth_mm=last["depth_mm"],
                 first_contact_s=first["time_s"] if first else None,
                 first_pair=pair, first_abs_nz=first[pair + "_abs_nz"] if first else None,
                 peak_N=max(max(c["left_N"], c["right_N"]) for c in contacts),
                 contact_s=sum(bool(c["left_N"] or c["right_N"]) for c in contacts)*.002,
                 normal_impulse_Ns=sum(c["left_N"] + c["right_N"] for c in contacts)*.002,
                 grip_gaps=sum(min(c["left_tip_N"], c["right_tip_N"]) <= 0 for c in contacts),
                 settling_s=settled, overshoot_mm=max(0., -float(z.min())),
                 z_crossings=int(np.count_nonzero(np.diff(signs))),
                 saturated_steps=sum(r["saturated"] for r in rows))
    for label in ("slip_mm", "rotation_deg", "ee_drift_deg", "left_deg", "right_deg",
                  "left_shift_mm", "right_shift_mm", "left_N", "right_N"):
        stats["peak_" + label] = float(max(abs(r[label]) for r in rows))
    return stats


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
