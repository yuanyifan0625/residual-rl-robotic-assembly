"""Load the Sawyer arm with Cartesian position control and its original gripper."""

import json
from pathlib import Path

import robosuite as suite
from robosuite.controllers import load_composite_controller_config


def sawyer_controller():
    """Keep Sawyer's gripper controller and replace only the arm controller."""
    cfg = load_composite_controller_config(robot="Sawyer")
    path = Path(suite.__file__).parent / "controllers/config/default/parts/osc_position.json"
    position = json.loads(path.read_text())
    position["gripper"] = cfg["body_parts"]["right"]["gripper"]
    cfg["body_parts"]["right"] = position
    return cfg
