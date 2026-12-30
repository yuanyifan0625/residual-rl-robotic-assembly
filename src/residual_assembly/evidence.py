"""Shared I/O for the fixed study plan, model fingerprints and evidence tables."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import yaml

PLAN = Path("configs/paired_evaluation.yaml")


def load_plan():
    return yaml.safe_load(PLAN.read_text())


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda v: v.item()) + "\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()
