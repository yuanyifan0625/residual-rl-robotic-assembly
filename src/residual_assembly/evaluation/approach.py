"""Fixed-clearance Sawyer approaches. Angles locate starts, not wrist rotations."""

import numpy as np

from .pd import Scenario, initialize, local_grip, vector_fields


MOVE, HOLD = 48, 32
SETUP_LIMITS = dict(position_mm=1., tilt_deg=2., speed_mm_s=5.)


def scenario(angle, *, x_jitter_mm=0.):
    """Shift the preparation target only. The insertion goal stays fixed."""
    nominal_mm = float(30 * np.tan(np.radians(angle)))
    return Scenario(f"angle{angle:+03d}", start_shift_mm=nominal_mm + x_jitter_mm)


def bottom_center(env):
    block = env.d.body("insert")
    return block.xpos - env.m.geom("insert").size[2] * block.xmat.reshape(3, 3)[:, 2]


def bottom_sample(sample):
    return np.array([sample["bottom_" + a] for a in "xyz"])


def rim_center(scene):
    return scene.start - [0, 0, (scene.clearance_mm + scene.insert_mm[2] / 2) / 1000]


def prepare(env, gains, angle, *, x_jitter_mm=0.):
    """Run identical-duration OSC moves before measuring d and clearing PD history."""
    case = scenario(angle, x_jitter_mm=x_jitter_mm)
    env.reset()
    env.begin_control()
    env.contact_details = True
    home, grip = env.ee, local_grip(env)
    prep, samples = [], []
    for i in range(1, MOVE + HOLD + 1):
        u = min(i / MOVE, 1.)
        offset = case.start_shift_mm * (10*u**3 - 15*u**4 + 6*u**5)
        target = home + [offset / 1000, 0, 0]
        action = env.action_to(target)
        env.step(action)
        samples.extend(dict(s, step=i, time_s=s["time_s"] - env.start_time) for s in env.samples)
        prep.append(dict(step=i, requested_shift_mm=offset,
                         **vector_fields("osc", action[:3]), **vector_fields("ee_m", env.ee),
                         slip_mm=np.linalg.norm(local_grip(env) - grip),
                         clipped=bool(np.any(np.abs(action[:3]) >= 1.))))
    if len(samples) != 25 * (MOVE + HOLD):
        raise RuntimeError("Incomplete preparation")
    tip = bottom_center(env)
    velocity = (tip - bottom_sample(samples[-1])) * 1000 / env.m.opt.timestep
    xyz = 1000 * (tip - rim_center(env.scene))
    tilt = np.degrees(np.arccos(np.clip(env.d.body("insert").xmat[8], -1, 1)))
    checks = {
        "position": np.max(abs(xyz - [case.start_shift_mm, 0, 30])) <= SETUP_LIMITS["position_mm"],
        "tilt": tilt <= SETUP_LIMITS["tilt_deg"],
        "speed": np.linalg.norm(velocity) <= SETUP_LIMITS["speed_mm_s"],
        "grip": env.grasped,
        "prior_load": not any(s["left_N"] or s["right_N"] for s in samples),
    }
    setup = dict(angle_deg=angle, target_x_mm=case.start_shift_mm,
                 actual_deg=np.degrees(np.arctan2(xyz[0], xyz[2])),
                 **vector_fields("bottom_mm", xyz), **vector_fields("velocity_mm_s", velocity),
                 speed_mm_s=np.linalg.norm(velocity), tilt_deg=tilt,
                 prep_slip_mm=max(r["slip_mm"] for r in prep),
                 prep_clipped=sum(r["clipped"] for r in prep),
                 prep_grip_gaps=sum(min(s["left_tip_N"], s["right_tip_N"]) <= 0 for s in samples),
                 rejected="|".join(k for k, ok in checks.items() if not ok))
    controller, initial = initialize(env, gains, case, env.mark_start())
    initial["setup"] = setup
    return controller, initial, prep, samples
