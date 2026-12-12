"""Predict sustained braking demand when an abrupt camera range update suggests a slow lead."""

import hashlib
import math

import numpy as np
from safetensors import safe_open

from .cruise import following_speed_after_step
from .trajectory_planner import pedal_acceleration

FILE = "brake-onset.safetensors"
SCHEMA = "westward-brake-onset-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["beta"]:
            raise ValueError("Different brake onset parent")
        w = f.get_tensor("beta")
    if w.shape != (36,) or not np.isfinite(w).all():
        raise ValueError("Invalid brake onset weights")
    return tuple(map(float, w))


def features(packet, scene):
    q = packet["vision"]
    b = packet["vehicle"]
    p = scene["plans"][1]
    v = b["wheelSpeedMps"]
    old = p["targetMps"]
    a = b["longitudinalAccelMps2"]
    cur = pedal_acceleration(v, old)
    cap = packet["routeEstimate"]["curveSpeedMph"] * 0.44704
    g = q["frontGapM"]
    c = q["closingMps"]
    if not (
        p["name"] == "proceed"
        and p["allowed"]
        and p["indicator"] == "off"
        and b["gear"] == "D"
        and old > 1.25
        and cap > v + 0.1
        and g
        and 4 < g <= 30
        and c is not None
        and c >= 0.15
        and v >= 2
        and cur <= -0.8
        and cur <= a - 0.3
    ):
        return
    if (
        p.get("targetLaneSide")
        or p.get("conflict")
        or p.get("turnApexAheadM") is not None
        or p.get("reserveGain")
        or "stopBeforeM" in p
        or scene["rule"]
        or scene["crosswalk"]
        or scene["occludedSides"]
        or scene["stopPositionM"] is not None
        or scene["signal"]["aspect"] in ("red", "amber")
        or scene.get("inboundReserve")
        or "laneEndAheadM" in scene
        or packet["surround"]["cornerHazard"]
        or q["trackedRearPanel"]
        or q["rearBrakeFaces"]
        or q["rearLampHousings"]
    ):
        return
    if any(
        a["kind"] not in ("car", "truck", "bus") and abs(a["at"][0]) < 5 and -2 < a["at"][1] < g + 8
        for a in scene["actors"]
    ):
        return
    # Even if the lead is standing still, keep two full intervals of
    # coasting and room to stop at 5.2 m/s². The applied command brakes.
    room = g - (2.7 + 0.4 * v + v * v / 10.4)
    if room < 0:
        return
    views = q["mainLead"], q["wideLead"]
    if (
        all(z and abs(z["gapM"] - g) < 1 for z in views)
        and following_speed_after_step(v, g, max(0.0, v - c), 0.2) < v
    ):
        return
    x = [
        1.0,
        g / 20,
        v / 10,
        c / 10,
        cur / 3,
        a / 3,
        room / 10,
        (v - c) / 10,
        cap / 10,
        (cap - v) / 6,
        old / 10,
        float(q["rangeAcquired"]),
        float(q["provisionalRange"]),
        float(q["rangeObserved"]),
        float(q["openingTrace"]),
        float(c >= v),
        b["pitchDeg"] / 6,
        abs(b["yawRateDegS"]) / 10,
        abs(b["rackDeg"]) / 15,
        q["laneInlierFraction"] or 0.0,
    ]
    for z in views:
        if z:
            x.extend(
                [
                    1.0,
                    z["confidence"],
                    0.5 * abs(z["rightM"]),
                    min(10, abs(z["gapM"] - g)) * 0.1,
                    float("trackId" in z),
                    min(3, z["imageBox"][3] / 20),
                    float(z["kind"] == "car"),
                    min(5, z["imageBox"][2] / max(z["imageBox"][3], 1)) * 0.5,
                ]
            )
        else:
            x.extend([0.0] * 8)
    return np.array(x), v, cur, a, c, room, v - 0.85 * 0.2


def proposal(data, weights):
    x, v, cur, a, c, room, _ = data
    if room < 1 or c <= 0.55 * v or a < -0.5 or cur >= -2:
        return
    step = min(-0.85 - cur, a - cur, float(x @ weights), 1.8)
    if step < 0.25:
        return
    # Round toward stronger braking. The actual first pedal target is
    # swept again before it can enter D1's menu.
    target = math.floor((v + (cur + step) / 1.2) * 100) / 100
    if target > 1.25 and cur + 0.2 < pedal_acceleration(v, target) <= -0.85:
        return target
