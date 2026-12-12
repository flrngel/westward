"""Calibrate sustained negative depth rate on a distant lane-aligned motor vehicle."""

import hashlib
import math

from safetensors import safe_open

from .oncoming import reference

FILE = "depth-rate.safetensors"
SCHEMA = "westward-depth-rate-v1"
EXTRA_MARGIN = 0.22


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["decay"]:
            raise ValueError("Incompatible depth velocity prior")
        gain = f.get_tensor("decay")
    if gain.shape != (1,) or not 0 < gain[0] <= 1:
        raise ValueError("Invalid depth velocity decay")
    return float(gain[0])


def features(a, lane, gap):
    b = a["footprint"]
    if (
        a["kind"] not in ("car", "truck", "bus")
        or a.get("cycleAmbiguous")
        or not a["forecast"]
        or a.get("motionQuarterSeconds")
        or a.get("unimpededForecast")
        or a["ageS"] > 0.21
        or b.get("axisDeg") is None
        or a["relation"].startswith("blocking")
        or not b.get("cameraCount")
        or (b.get("boxIoU") or 0) < 0.55
    ):
        return
    x, z = b["center"]
    if not (13 < z < 51 and -0.75 < x < 5.5) or (gap is not None and gap <= z * 0.5):
        return
    vx, vz = (p - r for p, r in zip(a["forecast"][0], a["at"], strict=True))
    if vz >= -3 or abs(vx) >= 1.5:
        return
    pose = reference(lane, z)
    if not pose:
        return
    center, slope = pose
    side = x - center
    yaw = (b["axisDeg"] - math.degrees(math.atan(slope)) + 90) % 180 - 90
    # Keep the original forecast for opposing lanes, turns and plausible cross traffic.
    if not -0.85 < side <= 8 or abs(slope) > 0.6 or abs(yaw) > 24 or abs(vx - vz * slope) >= 2:
        return
    return vx, vz


def displacement(values, gain, t):
    vx, vz = values
    # Keep every observation and the first second of approach. Never predict
    # a reversal away from us, even if the measured vehicle was driving away.
    return vx * t, vz * (t - gain * max(0.0, t - 1.0))


def update(gain, actors, lane, gap):
    for actor in actors:
        x = features(actor, lane, gap)
        if x is None:
            continue
        movement = [[*displacement(x, gain, i / 4), 0.0] for i in range(1, 13)]
        actor["motionQuarterSeconds"] = movement
        actor["poseAllowanceM"] = actor.get("poseAllowanceM", 0.0) + EXTRA_MARGIN
        actor["forecastSource"] = "camera depth rate decay"
        u, v = actor["at"]
        actor["forecast"] = [[round(u + dx, 2), round(v + dz, 2)] for dx, dz, _ in movement[3::4]]
