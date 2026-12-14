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
    if w.shape not in ((34,), (46,)) or not np.isfinite(w).all():
        raise ValueError("Invalid pacing residual")
    return tuple(map(float, w))


def features(obs, scene, *, balanced=False):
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
        or not (
            1 < v < 17
            and 4 < g < 30
            and cap > v + 0.15
            and v - c > (0.35 if balanced else 1.2)
            and old > 1.3
        )
        or q["rangeAcquired"]
        or not q["rangeObserved"]
        or q["provisionalRange"]
        or q["rearBrakeFaces"]
        or q["trackedRearPanel"]
        or (not balanced and q["rearLampHousings"])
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
    if not balanced and (ceiling - old < 0.06 or pedal_acceleration(v, ceiling) < cur + 0.1):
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
    if balanced:
        # Freeze a stationary-leader reserve independent of inferred range rate.
        # The second head can also trim excessive throttle on approach.
        ceiling = min(ceiling, following_speed_after_step(v, g - 0.6, 0.0, 0.2))
        if ceiling < v + 0.2 or g <= 2.7 + v:
            return
        match = views[0].get("trackId") is not None and views[0].get("trackId") == views[1].get("trackId")
        x.extend(
            [
                float(match),
                abs(errors[0] - errors[1]),
                min(cur, 0),
                max(acc - cur, 0),
                max(cur - acc, 0),
                min(ceiling - v, 3),
                float(old >= 5),
                float(c < 0),
                max(c, 0) * max(cur, 0),
                min(acc, 0) * max(cur, 0),
                max(acc, 0) * min(cur, 0),
                (g - 2.7) / max(v, 2) - 1.4,
            ]
        )
    return np.clip(x, -3, 3), v, old, acc, c, ceiling


def proposal(data, weights):
    x, v, old, acc, c, ceiling = data
    if len(weights) == 46:
        return balance(data, weights)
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


def balance(data, weights):
    """Blend a pulse toward the measured acceleration without reversing the pedal."""
    x, v, old, acc, _c, ceiling = data
    cur = pedal_acceleration(v, old)
    estimate = float(x @ weights)
    # Do not strengthen a brake request or chase an unconfirmed acceleration.
    if estimate > 0 and acc > cur:
        delta = min(estimate, 1.65, acc - cur, (0 if cur <= 0 else 3.55) - cur)
    elif estimate < 0 and cur > 0 and acc <= 0:
        delta = max(estimate, -1.1, max(0, acc) - cur)
    else:
        return
    if abs(delta) < 0.15:
        return
    demand = cur + delta
    gain = 2.4 if demand > 0 and old >= 5 else 1.2
    # Round toward the original pedal. Reject discontinuities across
    # the controller's low-speed gain switch.
    raw = min(v + demand / gain, ceiling)
    target = (np.floor if delta > 0 else np.ceil)(raw * 100) / 100
    new = pedal_acceleration(v, target)
    if (
        target <= ceiling
        and target > 1.3
        and abs(target - old) >= 0.04
        and cur * new >= 0
        and 0.09 < abs(new - cur) <= abs(delta) + 1e-6
        and (new - cur) * delta > 0
    ):
        return float(target)
