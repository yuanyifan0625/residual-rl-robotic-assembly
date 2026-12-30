"""Three-block MJCF shared by the geometry tests and the Sawyer task."""

from dataclasses import astuple, dataclass
from pathlib import Path
from xml.etree.ElementTree import SubElement

import numpy as np
import yaml


def vector(values):
    return " ".join(map(str, values))


@dataclass(frozen=True)
class Scene:
    insert_mm: list
    side_mm: list
    gap_mm: float
    chamfer_mm: float
    density_kg_m3: float
    friction: float
    contact_time_s: float
    clearance_mm: float
    depth_mm: float
    platform_xy_mm: list
    platform_width_mm: float
    table_z_mm: float
    grip_z_mm: float
    grip_offset_mm: float
    wrist_rad: float
    settle_steps: int
    tilt_cost_m_per_rad: float

    def __post_init__(self):
        for value, size in ((self.insert_mm, 3), (self.side_mm, 3), (self.platform_xy_mm, 2)):
            if np.shape(value) != (size,):
                raise ValueError(f"Expected a vector of length {size}")
        if not all(np.isfinite(v).all() for v in astuple(self)):
            raise ValueError("All scene values must be finite")
        if (type(self.settle_steps) is not int or not 1 <= self.settle_steps < 100
                or self.contact_time_s < .004 or self.platform_width_mm <= 0
                or self.density_kg_m3 <= 0 or self.friction < 0 or self.tilt_cost_m_per_rad < 0
                or min(*self.insert_mm, *self.side_mm) <= 0):
            raise ValueError("Invalid scene dimensions, contact settings or settling duration")

    @classmethod
    def load(cls, path="configs/environment.yaml"):
        return cls(**yaml.safe_load(Path(path).read_text()))

    @property
    def start(self):
        return np.array([*self.platform_xy_mm, self.grip_z_mm - self.grip_offset_mm]) / 1000

    @property
    def goal(self):
        return self.start - [0, 0, (self.clearance_mm + self.depth_mm) / 1000]

    @property
    def floor_z(self):
        return self.start[2] - (self.insert_mm[2] / 2 + self.clearance_mm + self.side_mm[2]) / 1000

    def build(self, asset, world):
        """Add the platform and three blocks to existing MJCF elements."""
        x, y = self.start[:2]
        z = self.floor_z
        height = z - self.table_z_mm / 1000
        w, d, h = np.asarray(self.side_mm) / 2000
        c = self.chamfer_mm / 1000
        if not (0 <= c < 2 * min(w, h) and height > 0 and self.gap_mm > 0):
            raise ValueError("Invalid chamfer, platform height or gap")
        material = dict(friction=f"{self.friction} 0.005 0.0001", group="0",
                        solref=f"{self.contact_time_s} 1", solimp="0.99 0.99 0.001",
                        contype="1", conaffinity="1", density=str(self.density_kg_m3))
        half = self.platform_width_mm / 2000
        SubElement(world, "geom", name="platform", type="box", size=vector([half, half, height / 2]),
                   pos=vector([x, y, z - height / 2]), rgba="0.22 0.30 0.38 1", **material)
        for name, sign in (("left", -1), ("right", 1)):
            # Keep the same mesh contact path and omit a duplicate corner at zero bevel.
            outline = [(-w, -h), (w, -h), (w, h), (-w + c, h)]
            if c > 0:
                outline.append((-w, h - c))
            vertices = [(sign * u, v, t) for v in (-d, d) for u, t in outline]
            SubElement(asset, "mesh", name=name, inertia="exact", vertex=vector(np.ravel(vertices)))
            center = [x + sign * (w + self.gap_mm / 2000), y, z + h]
            side = SubElement(world, "body", name=name, pos=vector(center))
            for axis, direction in (("x", "1 0 0"), ("y", "0 1 0")):
                SubElement(side, "joint", type="slide", name=f"{name}_{axis}", axis=direction)
            # Outward tipping lifts the inner corner instead of burying the outer one.
            SubElement(side, "joint", type="hinge", name=f"{name}_tilt", axis="0 1 0",
                       pos=vector([sign * w, 0, -h]))
            SubElement(side, "geom", type="mesh", mesh=name, name=name,
                       rgba="0.08 0.55 0.57 1", **material)

        block = SubElement(world, "body", name="insert", pos=vector(self.start))
        SubElement(block, "freejoint", name="insert_free")
        SubElement(block, "geom", name="insert", type="box", priority="1",
                   size=vector(np.asarray(self.insert_mm) / 2000),
                   rgba="0.98 0.43 0.10 1", **material)

        # robosuite computes inertia from group 0 only. Hide it for the viewer.
        for name in ("platform", "left", "right", "insert"):
            parent = world if name == "platform" else world.find(f"body[@name='{name}']")
            physical = parent.find(f"geom[@name='{name}']")
            visual = dict(physical.attrib, name=name + "_visual", group="1", density="0",
                          contype="0", conaffinity="0")
            SubElement(parent, "geom", **visual)
