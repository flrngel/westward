"""Estimate the probability of retaining room for a full stop after the next camera exposure."""

import math

import numpy as np
from drivers.local_vision import moving_reserve
from drivers.local_vision import visual_reserve as camera
from drivers.local_vision.cruise import following_speed_after_step
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.oncoming import reference
from drivers.local_vision.trajectory_planner import pedal_acceleration

FILE = "clearance-budget.safetensors"
SCHEMA = "westward-clearance-budget-v1"
THRESHOLD = 0.99
COAST_FILE = "coast-budget.safetensors"
COAST_SCHEMA = "westward-coast-budget-v1"
COAST_THRESHOLD = 0.90


def coasting(speed, gap, lead, reduction, target):
    """Only soften a distinct brake command with surplus following room."""
    return (
        speed > 4.5
        and reduction > 0.5
        and lead < speed - 2
        and gap >= 2.7 + 1.3 * speed
        and target <= speed
    )


def budget(v, step, decel=3.8, reaction=0.45):
    after = v + 0.2 * step
    return 2.7 + 0.1 * (v + after) + after * reaction + after * after / (2 * decel)


def base_features(packet, scene, image):
    b = packet["vehicle"]
    q = packet["vision"]
    g = q["frontGapM"]
    lane = scene["lane"]
    tracks = []
    for a in scene["actors"]:
        body = a.get("observedFootprint") or a["footprint"]
        x, z = body["center"]
        if not 0 < z < 42:
            continue
        mid, slope = reference(lane, z) or (0, 0)
        yaw = math.radians(body["axisDeg"] or 0) - math.atan(slope)
        width = abs(math.cos(yaw)) * body["widthM"] + abs(math.sin(yaw)) * body["lengthM"]
        depth = abs(math.cos(yaw)) * body["lengthM"] + abs(math.sin(yaw)) * body["widthM"]
        edge = abs(x - mid) - 0.5 * width
        gap = z - 0.5 * depth - 2.33
        vx, vz = [i - u for i, u in zip(a["forecast"][0], a["at"])] if a["forecast"] else [0, 0]
        tracks.append(
            [
                gap,
                edge,
                vz,
                abs(vx - slope * vz),
                a["ageS"],
                body.get("cameraCount", 0),
                body.get("boxIoU", 0),
                abs(math.sin(yaw)),
                float(a["kind"] in ("car", "truck", "bus")),
            ]
        )
    absent = [45, 8, 0, 0, 2, 0, 0, 0, 0]
    on_path = min((t for t in tracks if t[1] < 1.35), default=absent)
    nearest = min(tracks, key=lambda t: abs(t[0] - g) + max(0, t[1] - 1) * 2, default=absent)
    return np.r_[
        moving_reserve.features(packet, scene, image),
        on_path,
        nearest,
        on_path[0] - g,
        nearest[0] - g,
        len(tracks),
        bool(q["rearBrakeFaces"]),
        bool(q["trackedRearPanel"]),
        len(q["rangeSources"]),
        abs(b["lateralAccelMps2"]),
        abs(b["rackDeg"]),
    ]


def input_for(x, required):
    return np.r_[x, required, required - x[1], required - x[152], required - x[161]]


def permits(packet, scene):
    p = scene["plans"][1]
    q = packet["vision"]
    v = packet["vehicle"]["wheelSpeedMps"]
    g = q["frontGapM"]
    if not (
        v > 1
        and g is not None
        and 3.5 < g < 29
        and packet["vehicle"]["gear"] == "D"
        and p["name"] == "proceed"
        and p["allowed"]
        and p["indicator"] == "off"
        and not p["targetLaneSide"]
        and not p["conflict"]
        and p["targetMps"] > 1.25
        and scene["stopPositionM"] is None
        and not scene["rule"]
        and not scene["occludedSides"]
        and not scene.get("crosswalk")
        and not scene.get("inboundReserve")
        and not scene.get("passingReserve")
        and "laneEndAheadM" not in scene
        and "turnApexAheadM" not in p
        and scene["signal"]["aspect"] not in ("red", "amber")
        and not packet["surround"]["cornerHazard"]
        and not q["rearBrakeFaces"]
        and not q["trackedRearPanel"]
        and not any(
            a["kind"] not in ("car", "truck", "bus") and abs(a["at"][0]) < 5 and -3 < a["at"][1] < g + 8
            for a in scene["actors"]
        )
        and all(not a or a["kind"] in ("car", "bus", "truck") for a in (q["mainLead"], q["wideLead"]))
    ):
        return False
    return True


def alternatives(packet, scene):
    if not permits(packet, scene):
        return
    q = packet["vision"]
    v = packet["vehicle"]["wheelSpeedMps"]
    g = q["frontGapM"]
    cap = packet["routeEstimate"]["curveSpeedMph"] * 0.44704
    p = scene["plans"][1]
    base = pedal_acceleration(v, p["targetMps"], reserve_gain=p.get("reserveGain"))
    if v >= cap or base > 1 or g < 4 + v:
        return
    confirmed = all(a and abs(a["gapM"] - g) < 1 for a in (q["mainLead"], q["wideLead"]))
    limit = following_speed_after_step(v, g, max(0, v - (q["closingMps"] or 0)), 0.2) if confirmed else cap
    prev = None
    for delta in (0.65, 0, -0.8, -1.6):
        t = math.floor(100 * min(cap, v + delta)) / 100
        step = pedal_acceleration(v, t)
        if t == prev or t <= p["targetMps"] + 0.12 or step < base + 0.3 or v + 0.2 * step > limit:
            continue
        if budget(v, step, 6.4, 0.25) > g:
            continue
        required = budget(v, step)
        if required > 29:
            continue
        yield t, required, step - base
        prev = t


def load(path):
    if (path / COAST_FILE).exists():
        if (path / FILE).exists():
            raise ValueError("Only one clearance estimator may control the same interval")
        return {"coast": camera.load(path / COAST_FILE, path / WEIGHTS, schema=COAST_SCHEMA, width=182)}
    return camera.load(path / FILE, path / WEIGHTS, schema=SCHEMA, width=182)


def recheck(model, planner, prior, packet, scene, harness, jpeg):
    plan = scene["plans"][1]
    if any(
        k in plan
        for k in (
            "paceEvidence",
            "corridorEvidence",
            "queuePreviewMps2",
            "arcLead",
            "receivingLimitMps",
            "releaseEvidence",
            "pedalPreview",
            "reserveGain",
        )
    ):
        return
    candidates = list(alternatives(packet, scene))
    coast = isinstance(model, dict)
    v = packet["vehicle"]["wheelSpeedMps"]
    if coast:
        vis = packet["vision"]
        lead = max(0.0, v - (vis["closingMps"] or 0.0))
        candidates = [
            a for a in candidates if coasting(v, vis["frontGapM"], lead, v - plan["targetMps"], a[0])
        ]
        model = model["coast"]
    if not candidates:
        return
    image = camera.image_features(*camera.crop(jpeg), packet["vision"], packet["vehicle"], plan["path"])
    x = base_features(packet, scene, image)
    for target, required, _ in candidates:
        score = camera.probability(model, input_for(x, required))
        if score < (COAST_THRESHOLD if coast else THRESHOLD):
            continue
        limit = v + 0.2 * pedal_acceleration(v, target)
        camera.sweep(
            planner,
            prior,
            packet,
            scene,
            harness,
            target,
            limit,
            score,
            "camera clearance while coasting" if coast else "camera clearance at the proposed speed",
            requiredClearanceM=required,
        )
        return
