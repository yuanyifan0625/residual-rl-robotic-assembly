"""Verify runtime identity, imports and the upstream revision."""

import os
import sys
from importlib.metadata import version
from pathlib import Path

import mujoco
import rlkit
import robosuite
import torch
import torchvision
from rlkit.data_management.simple_replay_buffer import SimpleReplayBuffer
from rlkit.torch.networks import ConcatMlp, TanhMlpPolicy
from rlkit.torch.td3.td3 import TD3Trainer


def main():
    assert sys.version_info[:2] == (3, 12)
    assert os.getuid() != 0
    print(f"python={sys.version.split()[0]} uid={os.getuid()} gid={os.getgid()}")
    for name in ("numpy", "torch", "torchvision", "robosuite", "mujoco", "gym"):
        print(f"{name}={version(name)}")
    assert "Sawyer" in robosuite.ALL_ROBOTS
    for package in (mujoco, robosuite, torch, torchvision):
        assert package.__version__ == version(package.__name__)
    for cls in (SimpleReplayBuffer, ConcatMlp, TanhMlpPolicy, TD3Trainer):
        assert cls.__module__.startswith("rlkit.")
    revision = Path("/opt/rlkit.sha").read_text().strip()
    assert revision == os.environ["RLKIT_COMMIT"]
    assert Path(rlkit.__file__).resolve() == Path("/opt/rlkit/rlkit/__init__.py")
    print(f"PASS rlkit={revision} path={rlkit.__file__}")


if __name__ == "__main__":
    main()
