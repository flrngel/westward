"""Learn how much of an abrupt D1 following pedal change can be smoothed."""

import hashlib

import numpy as np
from safetensors import safe_open

from .cruise import following_speed_after_step, stopping_speed
from .trajectory_planner import pedal_acceleration

FILE = "pacing-residual.safetensors"
SCHEMA = "westward-pacing-residual-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return None
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["beta"]:
            raise ValueError("Incompatible pacing residual")
        w = f.get_tensor("beta")
    if w.shape != (34,) or not np.isfinite(w).all():
        raise ValueError("Invalid pacing residual")
    return tuple(map(float, w))


def features(obs, scene):
    p = scene["plans"][1]
    q, bus = obs["vision"], obs["vehicle"]
    g, c = q["frontGapM"], q["closingMps"]
    cap = obs["routeEstimate"]["curveSpeedMph"] * 0.44704
    v = bus["wheelSpeedMps"]
    old = p["targetMps"]
    if (
        p["name"] != "proceed"
        or not p["allowed"]
        or p["indicator"] != "off"
        or p.get("targetLaneSide")
        or p.get("turnApexAheadM") is not None
        or p.get("conflict")
        or "laneEndAheadM" in scene
        or scene["rule"]
        or scene["stopPositionM"] is not None
        or scene["occludedSides"]
        or obs["surround"]["cornerHazard"]
        or scene.get("inboundReserve")
        or scene["signal"]["aspect"] in ("red", "amber")
        or bus["gear"] != "D"
        or c is None
        or g is None
        or not (1 < v < 17 and 4 < g < 30 and cap > v + 0.15 and v - c > 1.2 and old > 1.3)
        or q["rangeAcquired"]
        or not q["rangeObserved"]
        or q["provisionalRange"]
        or q["rearBrakeFaces"]
        or q["trackedRearPanel"]
        or q["rearLampHousings"]
        or g <= c * 3
        or any(
            a["kind"] not in ("car", "truck", "bus") and abs(a["at"][0]) < 5 and -2 < a["at"][1] < g + 8
            for a in scene["actors"]
        )
    ):
        return
    u = v - c
    ceiling = min(
        cap, stopping_speed(g, u), following_speed_after_step(v, g, u, 0.2), (g - 2.7) / 1.15, old + 1.5
    )
    cur = pedal_acceleration(v, old)
    if ceiling - old < 0.06 or pedal_acceleration(v, ceiling) < cur + 0.1:
        return
    acc = bus["longitudinalAccelMps2"]
    views = [q[k] or {} for k in ("mainLead", "wideLead")]
    confidence = min(p.get("confidence", 0.0) for p in views)
    errors = [max(-4, min(4, (p.get("monocularGapM") or g) - g)) for p in views]
    x = [
        1.0,
        v / 10,
        c / 3,
        max(0.0, c) / 3,
        acc / 3,
        cur / 3,
        max(0.0, cur) / 3,
        (g - 2.7 - 1.4 * v) / 8,
        confidence,
        float(bool(q["rearLampHousings"])),
        (pedal_acceleration(v, ceiling) - cur) / 4,
        *errors,
        min(acc, 0),
        float(confidence > 0),
        c * c / 9,
        ceiling - v,
        max(0.0, ceiling - v),
        following_speed_after_step(v, g, 0.0, 0.2) - v,
        v / g,
        max(-2, min(2, bus["pitchDeg"] / 4)),
        min(2, abs(bus["yawRateDegS"]) / 5),
        min(2, abs(bus["rackDeg"]) / 25),
        abs(c) / 3,
        g / 10,
        max(0, 5 - v),
    ]
    for p in views:
        x.extend(
            [
                min(2, abs(p.get("rightM") or 0)),
                float(bool(p)),
                float(p.get("kind") == "truck"),
                p.get("confidence", 0.0),
            ]
        )
    return np.clip(x, -3, 3), v, old, acc, c, ceiling


def proposal(data, weights):
    x, v, old, acc, c, ceiling = data
    if v <= 5.5 or ceiling <= v + 0.6 or c >= 3:
        return
    current = pedal_acceleration(v, old)
    # Stay between the original request and measured acceleration. Keep
    # the original sign of a brake request and both stopping bounds.
    upper = 0.0 if current <= 0 else 3.55
    delta = min(0.8, acc - current, upper - current, float(x @ weights))
    if delta <= 0.12:
        return
    demand = current + delta
    target = min(ceiling, v + demand / (1.2 if demand <= 0 else 2.4))
    target = int(target * 100) / 100
    if target > old + 0.04 and current + 0.09 < pedal_acceleration(v, target) <= current + delta + 1e-6:
        return target
