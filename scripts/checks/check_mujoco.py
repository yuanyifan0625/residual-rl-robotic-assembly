"""Compare free fall against gravity, then check that the cube settles."""

from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parents[2] / "assets/drop.xml"


def load_scene():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def main():
    model, data = load_scene()
    z0 = data.qpos[2]
    radius = model.geom("cube").size[2]
    dt = model.opt.timestep
    gravity = -model.opt.gravity[2]
    expected = np.sqrt(2 * (z0 - radius) / gravity)
    contact_time = None
    for _ in range(round(1 / dt)):
        mujoco.mj_step(model, data)
        if data.ncon and contact_time is None:
            contact_time = data.time
    assert contact_time is not None and abs(contact_time - expected) <= 2 * dt
    assert np.isfinite(data.qpos).all() and data.ncon > 0
    assert abs(data.qpos[2] - radius) < 0.001 and abs(data.qvel[2]) < 0.001
    print(f"PASS physics dt={dt:g}s contact_step_end={contact_time:.4f}s "
          f"analytic={expected:.4f}s final_z={data.qpos[2]:.6f}m ncon={data.ncon}")


if __name__ == "__main__":
    main()
