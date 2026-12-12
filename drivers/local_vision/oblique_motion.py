"""Camera-range jitter in oblique views can look like a vehicle sliding sideways."""

import hashlib
import math

from safetensors import safe_open

FILE = "oblique-motion.safetensors"
SCHEMA = "westward-oblique-motion-v1"
EXTRA_MARGIN = 0.35


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["gain"]:
            raise ValueError("Incompatible lateral forecast")
        gain = f.get_tensor("gain")
    if gain.shape != (1,) or not 0 < gain[0] <= 1:
        raise ValueError("Invalid lateral forecast coefficient")
    return float(gain[0])


def features(a):
    b = a["footprint"]
    if (
        a["kind"] not in ("car", "truck", "bus")
        or a.get("cycleAmbiguous")
        or a["ageS"] > 0.21
        or b["axisDeg"] is None
        or not a["forecast"]
        or a.get("motionQuarterSeconds")
        or a.get("unimpededForecast")
    ):
        return
    x, z = b["center"]
    if not (3.5 < abs(x) < 27 and 2.5 < z < 40):
        return
    angle = math.radians(b["axisDeg"])
    sn, cs = math.sin(angle), math.cos(angle)
    vx, vz = (v - p for v, p in zip(a["forecast"][0], a["at"], strict=True))
    # A broadside vehicle or one moving across the line of sight could be
    # crossing. Only consider large transverse drift in a depth-sensitive view.
    if (
        abs(sn) >= 0.5
        or x * vx >= 0
        or abs(vx) < 2
        or abs(vz) < 1
        or abs(cs * vx - sn * vz) < 2
        or abs(cs * x - sn * z) < 0.32 * math.hypot(x, z)
    ):
        return
    return vx, vz, vz * sn / cs - vx


def displacement(values, gain, t):
    vx, vz, correction = values
    # Retain the measured sweep through the next control exposure.
    return vx * t + max(0.0, t - 0.25) * gain * correction, vz * t


def update(gain, actors):
    for a in actors:
        values = features(a)
        if values is None:
            continue
        a["motionQuarterSeconds"] = [[*displacement(values, gain, i / 4), 0.0] for i in range(1, 13)]
        a["poseAllowanceM"] = a.get("poseAllowanceM", 0.0) + EXTRA_MARGIN
        a["forecastSource"] = "oblique camera motion"
        x, z = a["at"]
        a["forecast"] = [
            [round(x + dx, 2), round(z + dz, 2)] for dx, dz, _ in a["motionQuarterSeconds"][3::4]
        ]
