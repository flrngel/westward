"""Project a two-camera lead against the checked arc instead of only the bumper's tangent."""

import hashlib
import math

import numpy as np
from safetensors import safe_open

from .cruise import following_speed_after_step, stopping_speed

FILE = "arc-lead.safetensors"
SCHEMA = "westward-arc-lead-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["beta"]:
            raise ValueError("Wrong arc lead weights")
        w = f.get_tensor("beta")
    if w.shape != (12,) or not np.isfinite(w).all():
        raise ValueError("Invalid arc lead estimator")
    return tuple(map(float, w))


def clearance(p, path):
    x, z = p["center"]
    if p["axisDeg"] is None or z < 6 or z > path[-1][1] - 2.5:
        return
    yaw = math.radians(p["axisDeg"])
    sy, cy = math.sin(yaw), math.cos(yaw)

    def ref(h):
        return np.interp(h, path[:, 1], path[:, 0])

    left = []
    for h in (-0.5, 0, 0.5):
        for w in (-0.5, 0.5):
            xx = x + cy * p["widthM"] * w + sy * p["lengthM"] * h
            zz = z - sy * p["widthM"] * w + cy * p["lengthM"] * h
            if zz > path[-1][1] or zz < 0:
                return
            left.append(ref(zz) - xx)
    slope = (ref(z + 2) - ref(z - 2)) / 4
    angle = abs(math.sin(yaw - math.atan(slope)))
    return float(min(left)), float(ref(z) - x), float(angle)


def measure(q, bus, tracks, plan, cap):
    g = q["frontGapM"]
    v = bus["wheelSpeedMps"]
    closing = q["closingMps"]
    if not (
        g
        and 8 < g < 26
        and 3 < v < 17
        and cap > v
        and closing is not None
        and q["rangeObserved"]
        and not (
            q["provisionalRange"] or q["rearBrakeFaces"] or q["trackedRearPanel"] or q["rearLampHousings"]
        )
    ):
        return
    if set(q["rangeSources"]) - {"frontMain", "frontWide"}:
        return
    main, wide = q["mainLead"], q["wideLead"]
    ids = {d.get("trackId") for d in (main, wide) if d and d["gapM"] <= g + 0.25}
    if len(ids) != 1 or None in ids:
        return
    a = next((x for x in tracks if x["id"] in ids and x["ageS"] < 0.01), None)
    if not a or a.get("cycleAmbiguous") or a["kind"] not in ("car", "truck", "bus"):
        return
    p = a.get("body")
    if not p or p.get("cameraCount", 0) < 2 or p.get("boxIoU", 0) < 0.76:
        return
    path = np.asarray(plan["path"], float)
    if path.shape[0] < 4 or np.min(np.diff(path[:, 1])) <= 0 or np.max(abs(path[:3, 0])) > 0.7:
        return
    geometry = clearance(p, path)
    if not geometry:
        return
    side, offset, angle = geometry
    if side < 0.7 or offset < 1.9 or angle > 0.48:
        return
    # An off-axis lead may conceal a second vehicle in our actual lane.
    bound = min([30.0, *(d["gapM"] for d in (main, wide) if d and d.get("trackId") not in ids)])
    for t in tracks:
        if t["ageS"] > 0.21 or t["id"] in ids:
            continue
        car = t.get("body")
        if not car:
            continue
        x, z = car["center"]
        if not 3 < z < 37:
            continue
        lateral = abs(x - np.interp(z, path[:, 1], path[:, 0]))
        angle_other = math.radians(car.get("axisDeg") or 0)
        if lateral < 1.45 + car["widthM"] / 2 + abs(math.sin(angle_other)) * car["lengthM"] / 2:
            bound = min(bound, z - 2.33 - car["lengthM"] / 2 - 0.5)
    x, z = p["center"]
    features = [
        1.0,
        side - 1,
        offset - 2,
        angle * 3,
        (z - 20) / 10,
        (bound - g) / 8,
        abs(x),
        float(a.get("relativeForwardMps") is not None),
        p["boxIoU"],
        p["cameraCount"] / 2,
        p["widthM"] / 2,
        g / 20,
    ]
    return np.asarray(features), float(bound), float(g), float(v), float(cap)


def scene_evidence(packet, scene):
    p = scene["plans"][1]
    q = packet["vision"]
    v = packet["vehicle"]
    s = packet["surround"]
    if not p["path"]:
        return
    return measure(q, v, s["tracks"], p, packet["routeEstimate"]["curveSpeedMph"] * 0.44704)


def eligible(packet, scene):
    p = scene["plans"][1]
    q = packet["vision"]
    v = packet["vehicle"]
    s = packet["surround"]
    g = q["frontGapM"]
    return not (
        p["name"] != "proceed"
        or not p["allowed"]
        or p["indicator"] != "off"
        or p.get("targetLaneSide")
        or p.get("conflict")
        or p.get("turnApexAheadM") is not None
        or any(
            k in p
            for k in ("reserveGain", "paceEvidence", "corridorEvidence", "releaseEvidence", "stopBeforeM")
        )
        or not g
        or not 1.25 < p["targetMps"] < v["wheelSpeedMps"] - 0.4
        or v["gear"] != "D"
        or s["cornerHazard"]
        or scene["rule"]
        or scene["stopPositionM"] is not None
        or scene["occludedSides"]
        or scene.get("inboundReserve")
        or "laneEndAheadM" in scene
        or scene["signal"]["aspect"] in ("red", "amber")
        or scene["crosswalk"]
        or scene["junction"]
        and abs(scene["junction"]["distanceM"]) < 20
        or any(
            a["kind"] not in ("car", "truck", "bus") and abs(a["at"][0]) < 5 and -2 < a["at"][1] < g + 8
            for a in scene["actors"]
        )
    )


def proposal(w, reading, target, closing):
    """Continue braking. Both stationary-leader envelopes must cover the next exposure."""
    from .trajectory_planner import pedal_acceleration

    x, bound, g, v, cap = reading
    if x[1] + 1 < 1.28 or x[2] + 2 < 2.55 or bound < g + 2 or closing is None or closing < 2:
        return
    increment = float(x @ w)
    if increment < 1.5:
        return
    d = min(bound - 0.25, 29.75, g + increment)
    ceiling = min(cap, following_speed_after_step(v, d, 0, 0.2), stopping_speed(d, 0))
    a = max(-3.2, min(-0.85, (ceiling - v) / 0.2))
    adjusted = math.floor(100 * (v + a / 1.2)) / 100
    actual = pedal_acceleration(v, adjusted)
    if actual <= pedal_acceleration(v, target) + 0.2 or v + 0.2 * actual > ceiling or adjusted <= target:
        return
    return adjusted, {
        "tangentGapM": g,
        "staticArcGapM": d,
        "ceilingMps": ceiling,
        "originalTargetMps": target,
    }


def recheck(weights, planner, prior, packet, scene, harness):
    """Change only a through plan which passes both original and revised sweeps."""
    from copy import deepcopy

    if not eligible(packet, scene):
        return
    reading = scene_evidence(packet, scene)
    if reading is None:
        return
    original = scene["plans"][1]
    change = proposal(weights, reading, original["targetMps"], packet["vision"]["closingMps"])
    if change is None:
        return
    target, evidence = change
    # Keep all measured actors and their motion. Only the redundant
    # longitudinal obstacle is measured along the turn. Treat it as stopped.
    trial = deepcopy(planner)
    trial.restore(prior)
    v = packet["vehicle"]["wheelSpeedMps"]
    d = evidence["staticArcGapM"]
    q = {**packet["vision"], "frontGapM": d, "closingMps": v, "timeToContactS": d / v}
    checked = trial.plan(
        {**packet, "vision": q},
        harness.route,
        harness.ground,
        harness.crossing,
        harness.edges,
        harness.time,
        False,
        harness.vectors,
        through_target=target,
    )
    p = checked["plans"][1]
    if (
        p["name"] == "proceed"
        and p["allowed"]
        and not p["conflict"]
        and not checked["rule"]
        and p["targetMps"] == target
        and p["path"] == original["path"]
        and checked["stopPositionM"] is None
    ):
        scene["plans"][1] = {**p, "arcLead": evidence}
