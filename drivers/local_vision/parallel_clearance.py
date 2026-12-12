"""Check whether a close left camera alert belongs to parallel motor traffic."""

import hashlib
import math

from safetensors import safe_open

FILE = "parallel-clearance.safetensors"
SCHEMA = "westward-parallel-clearance-v1"
SIZE = 11
SIDE_MARGIN = 0.55


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return None
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["beta"]:
            raise ValueError("Incompatible parallel clearance head")
        beta = f.get_tensor("beta")
    if beta.shape != (SIZE,) or not all(math.isfinite(x) for x in beta):
        raise ValueError("Invalid parallel clearance estimate")
    return tuple(map(float, beta))


def observation(a, track, v):
    b = a["footprint"]
    x, z = b["center"]
    if (
        not track
        or a["kind"] not in ("car", "truck", "bus")
        or a.get("cycleAmbiguous")
        or a["ageS"] > 0.21
        or not a["forecast"]
        or b.get("axisDeg") is None
        or track["relativeForwardMps"] is None
        or track["relativeRightMps"] is None
        or not (-7 < x < -1.85 and -4 < z < 10 and v >= 1.5)
    ):
        return
    vx = track["relativeRightMps"]
    vz = v + track["relativeForwardMps"]
    yaw = abs((b["axisDeg"] + 90) % 180 - 90)
    if yaw > 30 or vz < 1 or abs(v - vz) > 6 or abs(vx) > 2:
        return
    rad = math.radians(yaw)
    clearance = -x - 0.99 - 0.5 * (math.sin(rad) * b["lengthM"] + math.cos(rad) * b["widthM"])
    return [
        1.0,
        min(3.0, clearance),
        abs(v - vz) / 3,
        yaw / 8.0,
        vx / 0.8,
        abs(vx) / 0.8,
        z / 6.0,
        abs(z) / 6.0,
        v / 10.0,
        float(b.get("cameraCount", 0) > 1),
        float("front-wide" in a["views"]),
    ]


def support(a, values, gap):
    if values is None:
        return False
    v = values[8] * 10
    return (
        2 < v <= 13.5
        and a["ageS"] == 0
        and values[10]
        and -1 < values[6] * 6 < 5.5
        and values[1] > 0.85
        and max(values[2], values[3], values[5]) <= 1
        and (gap is None or gap > max(7.0, v * 1.3))
    )


def sweeps_clear(a, track, v, path, forecast):
    # Check the current position and every eighth of a second. A clean
    # corrected forecast cannot overrule conflicting raw optical motion.
    x, z = a["at"]
    raw = {
        **a,
        "motionQuarterSeconds": None,
        "forecast": [[x + track["relativeRightMps"], z + v + track["relativeForwardMps"]]],
    }
    dense = [(0.0, 0.0, 0.0, 0.0)]
    for pose in path:
        mid = tuple((l + r) / 2 for l, r in zip(dense[-1], pose, strict=True))
        dense.extend((mid, pose))
    return forecast(dense, [a, raw], side_margin=SIDE_MARGIN) is None


def predict(values, beta):
    return sum(f * w for f, w in zip(values, beta, strict=True))


def confirm(beta, a, packet, path, forecast):
    h = packet["surround"]["cornerHazard"]
    if h["side"] != "left" or h["crossing"] or h.get("predicted"):
        return
    track = next((t for t in packet["surround"]["tracks"] if t["id"] == a["id"]), None)
    v = packet["vehicle"]["wheelSpeedMps"]
    values = observation(a, track, v)
    if not support(a, values, packet["vision"]["frontGapM"]):
        return
    margin = predict(values, beta)
    if margin >= 2 * SIDE_MARGIN and sweeps_clear(a, track, v, path, forecast):
        return round(margin, 3)
