"""Resolve MuJoCo contact forces by pair at the physics rate."""

import mujoco as mj
import numpy as np


def sample_contacts(model, data, *, details=False):
    """After mj_step2, contact forces refer to the start of the integrated substep."""
    sample = dict(time_s=data.time - model.opt.timestep, left_N=0., right_N=0.,
                  left_tip_N=0., right_tip_N=0., penetration_mm=0., support_mm=0.,
                  left_abs_nz=None, right_abs_nz=None)
    if details:
        block = data.body("insert")
        bottom = block.xpos - model.geom("insert").size[2] * block.xmat.reshape(3, 3)[:, 2]
        sample.update(zip(("bottom_x", "bottom_y", "bottom_z"), bottom))
        sample.update(first_side=None, point_x=None, point_y=None, point_z=None,
                      normal_x=None, normal_y=None, normal_z=None)
    wrench = np.empty(6)
    for index, contact in enumerate(data.contact):
        names = {model.geom(g).name for g in contact.geom}
        if "platform" in names and names.intersection(("left", "right")):
            sample["support_mm"] = max(sample["support_mm"], -1000 * contact.dist)
        if "insert" not in names:
            continue
        other = (names - {"insert"}).pop()
        if other in ("left", "right"):
            key = other + "_N"
            sample["penetration_mm"] = max(sample["penetration_mm"], -1000 * contact.dist)
        elif other.startswith("gripper0_right_l_finger"):
            key = "left_tip_N"
        elif other.startswith("gripper0_right_r_finger"):
            key = "right_tip_N"
        else:
            continue
        mj.mj_contactForce(model, data, index, wrench)
        if other in ("left", "right") and wrench[0] > 0 and not sample[key]:
            # First loaded point of this pair, projected onto the side's local Z.
            up = data.body(other).xmat.reshape(3, 3)[:, 2]
            sample[other + "_abs_nz"] = float(abs(contact.frame[:3] @ up))
            if details and sample["first_side"] is None:
                # MuJoCo reports geom[0] -> geom[1]. Store side -> insert in world axes.
                sign = 1 if model.geom(contact.geom[0]).name == other else -1
                sample["first_side"] = other
                sample.update(zip(("point_x", "point_y", "point_z"), contact.pos.copy()))
                sample.update(zip(("normal_x", "normal_y", "normal_z"), sign * contact.frame[:3]))
        sample[key] += float(wrench[0])
    return sample
