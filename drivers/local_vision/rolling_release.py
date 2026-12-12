"""A bounded accelerator release for an already legal forward trajectory."""

import hashlib

import numpy as np
from safetensors import safe_open

from .rolling_pace import infer as infer

FILE = "rolling-release.safetensors"
SCHEMA = "westward-rolling-release-v1"


def release(features, speed, target, estimate, cut, fraction):
    if (
        speed < 4.5
        or target <= speed + 0.25
        or estimate > cut
        or not features[13]
        or features[15]
        or abs(features[4]) > 2.5
    ):
        return target
    # Never ask for braking. Maintain at least the current wheel speed.
    return max(speed, round(target - fraction * min(target - speed, 1.2), 2))


def discontinuity(model, measured, request):
    # A positive value keeps the original request. Only damp a positive
    # demand discontinuity while still decelerating.
    if measured >= 0 or request - measured < 1.0:
        return 1.0
    intercept, decel, jump, threshold = model["step"]
    return float(threshold - (intercept - measured * decel + (request - measured) * jump))


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        schema = f.metadata().get("schema")
        if schema not in (SCHEMA, SCHEMA + "-step") or f.metadata() != {
            "schema": schema,
            "base": hashlib.sha256(parent.read_bytes()).hexdigest(),
        }:
            raise ValueError("Different parent checkpoint")
        m = {k: f.get_tensor(k) for k in f.keys()}
    if schema == SCHEMA + "-step":
        if (
            set(m) != {"policy", "step"}
            or m["step"].shape != (4,)
            or not np.isfinite(m["step"]).all()
            or (m["step"][1:3] < 0).any()
            or m["step"][3] < 0
            or not np.array_equal(m["policy"], [0.0, 0.5])
        ):
            raise ValueError("Invalid throttle step calibration")
        return m
    if (
        m["policy"].shape != (2,)
        or m["parameters"].shape != (3,)
        or not 0 < m["policy"][1] <= 1
        or m["forest"].shape[1:] != (5,)
        or not all(np.isfinite(v).all() for v in m.values())
    ):
        raise ValueError("Invalid rolling release model")
    return m
