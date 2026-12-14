"""Check apparent closing speed against angular expansion in both front lenses."""

import math
from statistics import median

from safetensors import safe_open

from .depth_rate import meta as depth_meta
from .oncoming import reference

FILE = "optical-approach.safetensors"
EXTRA_MARGIN = 0.22
LENSES = ("front-main", "front-narrow")


def meta(parent):
    return {**depth_meta(parent), "schema": "westward-optical-approach-v1"}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["gain"]:
            raise ValueError("Wrong approach calibration")
        gain = f.get_tensor("gain")
    if gain.shape != (1,) or not 0 < gain[0] <= 1:
        raise ValueError("Invalid optical approach gain")
    return float(gain[0])


def history(previous, now, speed, tracks):
    # A track must be present at every exposure. Use strings to preserve IDs
    # across JSON restart boundaries.
    out = {}
    for a in tracks:
        boxes = a.get("imageBoxes", {})
        if a["ageS"] > 0.01 or a.get("cycleAmbiguous") or not all(k in boxes for k in LENSES):
            continue
        sizes = [u for k in LENSES for u in boxes[k][2:]]
        if len(sizes) != 4 or min(sizes) < 5:
            continue
        key = str(a["id"])
        prior = previous.get(key, [])
        if prior and abs(now - prior[-1][0] - 0.2) > 0.001:
            prior = []
        out[key] = prior[-2:] + [[now, speed, *sizes]]
    return out


def features(actor, lane, traces):
    trace = traces.get(str(actor["id"]), [])
    b = actor["footprint"]
    if (
        len(trace) != 3
        or not actor["forecast"]
        or actor["ageS"]
        or actor["kind"] not in ("car", "truck", "bus")
        or actor.get("cycleAmbiguous")
        or actor.get("motionQuarterSeconds")
        or actor.get("unimpededForecast")
        or actor["relation"].startswith("blocking")
        or b.get("axisDeg") is None
        or (b.get("cameraCount") or 0) < 2
        or (b.get("boxIoU") or 0) <= 0.6
    ):
        return
    x, z = b["center"]
    vx, vz = (p - r for p, r in zip(actor["forecast"][0], actor["at"], strict=True))
    pose = reference(lane, z)
    if not pose or not 13 < z < 51 or vz >= -1 or abs(vx) >= 6:
        return
    cx, slope = pose
    yaw = (b["axisDeg"] - math.degrees(math.atan(slope)) + 90) % 180 - 90
    if abs(slope) >= 0.5 or abs(yaw) >= 30:
        return
    # For a rigid object with fixed focal length, depth is inversely
    # proportional to apparent size. Estimate velocity in the observer frame.
    ego = sum(p[1] for p in trace) / 3
    rates = [
        min(24.0, max(-35.0, ego + (a - bb) / a * z / 0.4))
        for a, bb in zip(trace[0][2:], trace[-1][2:], strict=True)
    ]
    optical = median(rates)
    change = min(0.0, optical) - vz
    if change < 0.25:
        return
    # Calibrate on general traffic. Use only an off-axis track with lane
    # support and agreement of both measured widths and a third dimension.
    apply = (
        2.15 < abs(x - cx) <= 6
        and 1.8 < abs(x) < 7
        and z > 20
        and b["boxIoU"] > 0.65
        and abs(yaw) < 23
        and abs(slope) < 0.28
        and abs(vx) < 3
        and vz < -2
        and min(rates[0], rates[2]) > -1
        and optical > 1
        and sum(v > vz + 2 for v in rates) >= 3
    )
    return vx, vz, change, apply


def displacement(values, gain, t):
    vx, vz, change, _ = values
    return vx * t, vz * t + max(0.0, t - 0.5) * gain * change


def update(gain, actors, lane, traces):
    for actor in actors:
        x = features(actor, lane, traces)
        if x is None or not x[3]:
            continue
        movement = [[*displacement(x, gain, i / 4), 0.0] for i in range(1, 13)]
        actor["motionQuarterSeconds"] = movement
        actor["poseAllowanceM"] = actor.get("poseAllowanceM", 0.0) + EXTRA_MARGIN
        actor["forecastSource"] = "dual-lens expansion"
        u, v = actor["at"]
        actor["forecast"] = [[round(u + dx, 2), round(v + dz, 2)] for dx, dz, _ in movement[3::4]]
