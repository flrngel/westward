"""Fuse the observed lane divider with lane pitch when the curb includes a shoulder."""

import hashlib
import math

from safetensors import safe_open

FILE = "outer-lane.safetensors"
SCHEMA = "westward-outer-lane-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return None
    with safe_open(path, framework="numpy") as saved:
        if saved.metadata() != meta(parent) or list(saved.keys()) != ["gain"]:
            raise ValueError("Different D1 parent or outer lane schema")
        gain = saved.get_tensor("gain")
    if gain.shape != (1,) or not 0 < gain[0] <= 1:
        raise ValueError("Invalid outer lane weight")
    return float(gain[0])


def slope_at(boundaries, kind, x, z):
    for line in boundaries:
        if not line["evidence"] or line["kind"] != kind:
            continue
        (ax, az), (bx, bz) = line["points"]
        if not min(az, bz) - 0.01 <= z <= max(az, bz) + 0.01 or abs(bz - az) <= abs(bx - ax):
            continue
        slope = (bx - ax) / (bz - az)
        if abs(ax + (z - az) * slope - x) < 0.03:
            return slope


def anchors(lane, boundaries, offset):
    if not 3 <= abs(offset) <= 4:
        return
    sign = math.copysign(1, offset)
    for i, (center, z, left, right, ls, rs) in enumerate(lane):
        if not (
            0 <= z <= 13
            and ls == rs == "registered boundary"
            and abs(offset) <= right - left < abs(offset) + 1.5
        ):
            continue
        inner, outer = (left, right) if sign > 0 else (right, left)
        stripe = slope_at(boundaries, "divider", inner, z)
        edge = slope_at(boundaries, "edge", outer, z)
        if stripe is None or edge is None or abs(edge - stripe) > 0.12:
            continue
        # For an adjacent lane, the signed shift is exactly one lane pitch.
        # Project the half width onto this horizontal cross section.
        anchor = inner + 0.5 * offset * math.hypot(1, stripe)
        if min(anchor - left, right - anchor) >= 1.25 and 0.10 < sign * (center - anchor) < 0.65:
            yield i, anchor


def center_lane(lane, boundaries, offset, gain):
    adjusted = []
    for i, anchor in anchors(lane, boundaries, offset):
        row = lane[i]
        x = round(row[0] + gain * (anchor - row[0]), 2)
        if min(x - row[2], row[3] - x) >= 1.25:
            row[0] = x
            adjusted.append(i)
    return adjusted
