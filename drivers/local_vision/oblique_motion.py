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
    if gain.shape not in ((1,), (2,)) or not all(0 < v <= 1 for v in gain):
        raise ValueError("Invalid lateral forecast coefficient")
    return float(gain[0]) if len(gain) == 1 else tuple(map(float, gain))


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


def receding_drift(a, lane):
    """A depth jump on a foreshortened vehicle can imitate a cut-in.

    Only apply this forecast after the ordinary motion predictors decline.
    Preserve observed crossings, oblique fits and turns corroborated by
    both the body axis and track velocity.
    """
    from .oncoming import reference

    b = a["footprint"]
    x, z = b["center"]
    if (
        a["kind"] not in ("car", "truck", "bus")
        or a.get("cycleAmbiguous")
        or not a["forecast"]
        or a.get("motionQuarterSeconds")
        or a.get("unimpededForecast")
        or a["relation"].startswith("blocking")
        or a["ageS"] > 0.21
        or b.get("axisDeg") is None
        or (b.get("boxIoU") or 0) < 0.6
        or not 8 <= z <= 55
        or abs(x) < 2.4
    ):
        return
    pose = reference(lane, z)
    if not pose:
        return
    center, slope = pose
    side = x - center
    yaw = (b["axisDeg"] - math.degrees(math.atan(slope)) + 90) % 180 - 90
    if abs(slope) > 0.5 or side * x < 0 or not 2.7 <= abs(side) <= 18 or abs(yaw) > 20:
        return
    vx, vz = (p - r for p, r in zip(a["forecast"][0], a["at"], strict=True))
    drift = vx - slope * vz
    if abs(vz) < 1 or abs(drift) < 0.55 or drift * side >= 0:
        return
    if abs(vz * math.tan(math.radians(yaw))) > 0.7 and vz * yaw * drift > 0:
        return
    return vx, vz, -drift, 0.5


def displacement(values, gain, t):
    vx, vz, correction = values[:3]
    prefix = values[3] if len(values) == 4 else 0.25
    # Retain the measured sweep through the next control exposure.
    return vx * t + max(0.0, t - prefix) * gain * correction, vz * t


def update(gain, actors, lane=None):
    base, extension = gain if isinstance(gain, tuple) else (gain, None)
    for a in actors:
        values = features(a)
        gain = base
        if values is None and extension and lane:
            values = receding_drift(a, lane)
            gain = extension
        if values is None:
            continue
        a["motionQuarterSeconds"] = [[*displacement(values, gain, i / 4), 0.0] for i in range(1, 13)]
        a["poseAllowanceM"] = a.get("poseAllowanceM", 0.0) + EXTRA_MARGIN
        a["forecastSource"] = "lane-relative drift decay" if len(values) == 4 else "oblique camera motion"
        x, z = a["at"]
        a["forecast"] = [
            [round(x + dx, 2), round(z + dz, 2)] for dx, dz, _ in a["motionQuarterSeconds"][3::4]
        ]
