"""Estimate range-rate bias when the monocular body template changes."""

import hashlib
import math

from safetensors import safe_open


def history(old, now, tracks, vehicle):
    traces = {}
    yaw = vehicle["yawRateDegS"]
    for t in tracks:
        b = t.get("body")
        if (
            not b
            or b.get("axisDeg") is None
            or t["ageS"] > 0.03
            or t["kind"] not in ("car", "truck", "bus")
            or b.get("cameraCount") != 1
            or len(t["views"]) != 1
            or (b.get("boxIoU") or 0) < 0.6
        ):
            continue
        key = str(t["id"])
        x, z = b["center"]
        residual = math.hypot(x, z) - math.hypot(t["rightM"], t["forwardM"])
        views = t["views"]
        entry = [now, *views, b["lengthM"], b["heightM"], residual, b["axisDeg"], yaw]
        seq = old.get(key, [])
        traces[key] = (
            ([v for v in seq if v[1] == views[0] and 0.15 < now - v[0] < 1.22] + [entry])
            if seq and 0.15 < now - seq[-1][0] < 0.25
            else [entry]
        )
    return traces


def features(a, traces):
    b = a["footprint"]
    seq = traces.get(str(a["id"]), [])
    if (
        len(seq) < 3
        or a["kind"] not in ("car", "truck", "bus")
        or not a["forecast"]
        or a.get("cycleAmbiguous")
        or a.get("motionQuarterSeconds")
        or a.get("unimpededForecast")
        or a.get("sideCameraFootprint")
        or b.get("axisDeg") is None
        or a["ageS"] > 0.03
        or a["relation"].startswith("blocking")
    ):
        return
    x, z = b["center"]
    d = math.hypot(x, z)
    if not 8 < d < 45:
        return
    vx, vz = (u - v for u, v in zip(a["forecast"][0], a["at"], strict=True))
    approach = -(x * vx + z * vz) / d
    if approach < 2.5:
        return

    now, _, length, height, r, angle, _yaw = seq[-1]
    ang = math.radians(angle)
    nx, nz = math.cos(ang), -math.sin(ang)
    side = nx * vx + nz * vz
    incidence = (nx * x + nz * z) / d
    if abs(incidence) < 0.32 or abs(side) < 2 or side * incidence >= 0:
        return
    along = -side / incidence
    bias = min(approach, along)
    h = 0.0
    old = []
    change = False
    turn = []
    for prior, c in zip(reversed(seq[:-1]), reversed(seq[1:]), strict=True):
        if not 0.15 < c[0] - prior[0] < 0.25:
            return
        h += (prior[6] + c[6]) * 0.5 * (c[0] - prior[0])
        turn.append(abs((prior[5] - h - angle + 90) % 180 - 90))
        if now - prior[0] > 0.38:
            old.append((prior[4] - r) / (now - prior[0]))
            if prior[2] > length + 0.4 and prior[3] > height + 0.2:
                change = True
    if not old:
        return
    return (
        vx,
        vz,
        x / d * bias,
        z / d * bias,
        max(turn[:2]),
        max(old),
        min(old),
        change,
        abs(incidence),
        abs(side),
    )


FILE = "scale-motion.safetensors"
SCHEMA = "westward-scale-motion-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["gain"]:
            raise ValueError("Different scale-motion prior")
        gain = f.get_tensor("gain")
    if gain.shape != (1,) or not 0 < gain[0] <= 1:
        raise ValueError("Invalid radial gain")
    return float(gain[0])


def supported(values):
    # Learn in the oblique regime. A deployment also needs a discrete
    # template shrink and a second, consistent ground-contact measurement.
    return values and values[4] < 25 and values[5] > 1 and values[9] > 3


def deployed(values, actor):
    return supported(values) and values[7] and values[5] > 2 and actor["footprint"]["center"][1] > -5


def proposal(a, values, gain):
    # Keep all motion for the next half second. After that, remove at
    # most the apparent radial approach consistent with body slip.
    vx, vz, dx, dz = values[:4]
    motion = []
    for i in range(1, 13):
        t = i * 0.25
        w = gain * max(0.0, t - 0.5)
        motion.append([vx * t + w * dx, vz * t + w * dz, 0.0])
    return {**a, "motionQuarterSeconds": motion, "poseAllowanceM": a.get("poseAllowanceM", 0.0) + 0.35}


def verify(collision, actors, traces, gain, path, forecast):
    if collision["timeS"] <= 0.5:
        return
    a = next((a for a in actors if a["id"] == collision["actor"]), None)
    if not a:
        return
    values = features(a, traces)
    if not deployed(values, a):
        return
    # Require clearance for the fitted estimate and a partial correction.
    # Repeat the full forward sweep, including every other actor.
    for weight in (gain * 0.75, gain):
        updated = proposal(a, values, weight)
        if forecast(path, [updated if actor is a else actor for actor in actors]):
            return
    return {
        "actor": a["id"],
        "gain": gain,
        "original": collision,
        "adjustedQuarterSeconds": updated["motionQuarterSeconds"],
    }
