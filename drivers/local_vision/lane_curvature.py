"""Regularize isolated lane-center bends without moving any observed road edge."""

import hashlib

from safetensors import safe_open

FILE = "lane-curvature.safetensors"
SCHEMA = "westward-lane-curvature-v1"
LIMIT = 0.18


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["gain"]:
            raise ValueError("Incompatible lane curvature calibration")
        gain = f.get_tensor("gain")
    if gain.shape != (3,) or not all(0 <= v <= 0.5 for v in gain):
        raise ValueError("Invalid curvature gains")
    return tuple(map(float, gain))


def sections(lane):
    """Linear interpolation in physical distance, even at uneven station spacing."""
    if len(lane) < 6 or abs(lane[0][0]) > 0.7:
        return
    for i in range(1, 5):
        x, z, left, right, ls, rs = lane[i]
        a, b = lane[i - 1][:2]
        c, e = lane[i + 1][:2]
        if (
            not b + 2.5 < z < e - 2.5
            or min(x - left, right - x) < 1.27
            or max(abs(x - a) / (z - b), abs(c - x) / (e - z)) > 0.25
        ):
            continue
        y = a + (z - b) / (e - b) * (c - a)
        if abs(y - x) < 0.025 or abs(y - x) > 0.6 or min(y - left, right - y) < 1.25:
            continue
        if rs == "mapped width from median":
            kind = 0
        elif "route prior" in (ls, rs):
            kind = 1
        else:
            kind = 2
        yield i, kind, y - x


def regularize(lane, gain):
    # Read all stencils from the original samples. With each gain bounded
    # by one half the highest frequency cannot have its sign reversed.
    result = lane.copy()
    for i, kind, residual in sections(lane):
        x = lane[i][0]
        step = min(LIMIT, max(-LIMIT, gain[kind] * residual))
        result[i] = [round(x + step, 2), *lane[i][1:]]
    return result
