"""Estimate moving-leader support after a sudden camera range-rate loss."""

import math

from . import visual_reserve as camera
from .cruise import following_speed_after_step
from .trajectory_planner import pedal_acceleration


def evidence(packet, scene):
    """Join windshield proposals to the closest matching observed track. Never use the track ID as a feature."""
    q = packet["vision"]
    b = packet["vehicle"]
    v = b["wheelSpeedMps"]
    g = q["frontGapM"]
    c = q["closingMps"]
    p = scene["plans"][1]
    cap = packet["routeEstimate"]["curveSpeedMph"] * 0.44704
    if not (g and c is not None and 3 < g < 30 and 1 < v < 20 and q["rangeObserved"]):
        return
    main = q["mainLead"]
    wide = q["wideLead"]
    same = bool(main and wide and abs(main["gapM"] - g) < 1 and abs(wide["gapM"] - g) < 1)
    ag = next(
        (
            a
            for a in scene["actors"]
            if a["id"] in [o.get("trackId") for o in (main, wide) if o and abs(o["gapM"] - g) < 0.5]
        ),
        {},
    )
    speed = max(0.0, v - c)
    body = ag.get("footprint", {})
    x, z = body.get("center", (0, 0))
    track = ag.get("trackEvidence", {})
    vx, vz = track.get("motionMps") or (0, 0)
    fwd = ag.get("forecast") or []
    flow = fwd[0][1] - ag["at"][1] if fwd else 0
    vulnerable = any(
        a["kind"] not in ("car", "truck", "bus") and abs(a["at"][0]) < 5 and -2 < a["at"][1] < g + 9
        for a in scene["actors"]
    )
    valid = (
        b["gear"] == "D"
        and p["name"] == "proceed"
        and not p["targetLaneSide"]
        and p["indicator"] == "off"
        and not p.get("turnApexAheadM")
        and not scene["rule"]
        and scene["stopPositionM"] is None
        and not scene["occludedSides"]
        and not scene.get("inboundReserve")
        and "laneEndAheadM" not in scene
        and not scene["crosswalk"]
        and scene["signal"]["aspect"] not in ("red", "amber")
        and not packet["surround"]["cornerHazard"]
        and not vulnerable
        and not q["provisionalRange"]
        and not q["rearBrakeFaces"]
        and not q["trackedRearPanel"]
    )
    col = p.get("conflict") or {}
    row = [
        v,
        g,
        speed,
        c,
        cap,
        p["targetMps"],
        int(same),
        int(valid),
        int(p["allowed"]),
        b["longitudinalAccelMps2"],
        abs(b["yawRateDegS"]),
        b["pitchDeg"],
        q["rangeAcquired"],
        q["provisionalRange"],
        bool(q["rearBrakeFaces"]),
        bool(q["trackedRearPanel"]),
        bool(q["rearLampHousings"]),
        bool(ag),
        abs(x),
        z,
        z - g,
        body.get("cameraCount", 0),
        body.get("boxIoU") or 0,
        body.get("lengthM", 0),
        abs(math.sin(math.radians(body.get("axisDeg") or 0))),
        track.get("exposures", 0),
        track.get("weight", 0),
        abs(vx),
        vz,
        flow,
        vz - speed,
        flow - speed,
        ag.get("stationaryObservedS", 0),
        col.get("timeS", 4),
        vulnerable,
        ag.get("relation") == "ahead in lane",
        ag.get("relation") == "crossing path",
        g / v,
        g - v * 1.3,
        following_speed_after_step(v, g, speed, 0.2) - v,
        cap - v,
        p["targetMps"] - v,
    ]
    for obj in (main, wide):
        if obj:
            _u, _y, w, h = obj["imageBox"]
            row.extend(
                [
                    obj["gapM"] - g,
                    abs(obj["rightM"]),
                    obj["confidence"],
                    w,
                    h,
                    w * g,
                    h * g,
                    (obj.get("monocularGapM") or g) - g,
                    obj["kind"] == "car",
                ]
            )
        else:
            row.extend([0] * 9)
    if len(row) != WIDTH:
        raise ValueError("Incorrect range feature count")
    return row


FILE = "rate-recovery.safetensors"
SCHEMA = "westward-rate-recovery-v1"
WIDTH = 60


def load(path, parent):
    return camera.load(path / FILE, parent, schema=SCHEMA, width=WIDTH)


def action(x):
    """Check whether a smaller braking onset fits both raw and rolling stopping distances."""
    v, g, u, c, cap, t, confirmed, valid, ok, a = x[:10]
    if not (valid and ok and v < cap and c > 0.5 and t > 1.25 and t < v and v > 2):
        return
    # Include a full control interval and the stationary fallback even if
    # the camera rate turns out to describe the wrong vehicle.
    fallback = math.sqrt(max(0.0, 2 * 5.2 * (g - 2.7 - 0.4 * v)))
    limit = min(fallback, cap, following_speed_after_step(v, g, u, 0.2))
    if limit < v - 0.25:
        return
    base = pedal_acceleration(v, t)
    if g > 2.7 + 0.65 * v + v**2 / 9:
        base = max(base, min(-0.85, a - 1.1))
    if confirmed:
        base = min(base, (following_speed_after_step(v, g, u, 0.2) - v) * 5)
    # Preserve a decelerating command when the previous demand was braking.
    step = min(-0.05, base + 1.65, 5 * (limit - v))
    offer = math.floor(100 * (v + step / 1.2)) / 100
    actual = pedal_acceleration(v, offer)
    if offer > 1.25 and offer > t and actual > base + 0.2 and v + 0.2 * actual <= limit:
        return base, actual, offer, limit


def recheck(model, planner, prior, packet, scene, harness):
    x = evidence(packet, scene)
    if x is None:
        return
    q = action(x)
    if not q:
        return
    pred = camera.probability(model, x)
    if pred >= 0.85:
        camera.sweep(planner, prior, packet, scene, harness, q[2], q[3], pred, "rate recovery")
