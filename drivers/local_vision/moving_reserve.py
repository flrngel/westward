"""Judge a small change to D1's checked cruise demand using visual following evidence."""

import math

import numpy as np

from . import visual_reserve as camera
from .cruise import following_speed_after_step
from .trajectory_planner import pedal_acceleration

FILE = "moving-reserve.safetensors"
SCHEMA = "westward-moving-reserve-v1"
WIDTH = 152
FLOW_FILE = "moving-flow.safetensors"
FLOW_SCHEMA = "westward-moving-flow-v1"
FLOW_THRESHOLD = 0.85


def load(path, parent):
    flow = (path / FLOW_FILE).exists()
    if flow and (path / FILE).exists():
        raise ValueError("Choose one rolling reserve")
    if flow:
        return {"flow": camera.load(path / FLOW_FILE, parent, schema=FLOW_SCHEMA, width=WIDTH)}
    return camera.load(path / FILE, parent, schema=SCHEMA, width=WIDTH)


def flow_room(v, gap, lead, cap, step):
    # Restore the moving headway only when the measured stop reserve also
    # survives simultaneous errors in range and lead velocity.
    limit = following_speed_after_step(v, gap - 0.6, max(0.0, lead - 0.6), 0.2)
    headway = 1.2 if cap <= 30 * 0.44704 else 1.4
    return limit, gap >= 2.7 + headway * v and v + 0.2 * step <= limit


def propose(packet, scene, *, flow=False):
    q = packet["vision"]
    bus = packet["vehicle"]
    p = scene["plans"][1]
    t = p["targetMps"]
    g = q["frontGapM"]
    v = bus["wheelSpeedMps"]
    cap = packet["routeEstimate"]["curveSpeedMph"] * 0.44704
    if (
        not g
        or not 3.5 < g < 29
        or not 1 < v < cap
        or bus["gear"] != "D"
        or p["name"] != "proceed"
        or not p["allowed"]
        or p["indicator"] != "off"
        or p["targetLaneSide"]
        or t < 1.25
        or p.get("turnApexAheadM") is not None
        or p.get("conflict")
        or scene["rule"]
        or scene["stopPositionM"] is not None
        or scene["crosswalk"]
        or scene["occludedSides"]
        or "laneEndAheadM" in scene
        or scene.get("inboundReserve")
        or scene["signal"]["aspect"] in ("red", "amber")
        or packet["surround"]["cornerHazard"]
        or q["trackedRearPanel"]
        or q["rearBrakeFaces"]
        or any(
            a["kind"] not in ("car", "truck", "bus") and abs(a["at"][0]) < 5 and -2 < a["at"][1] < g + 8
            for a in scene["actors"]
        )
    ):
        return
    u = max(0.0, v - (q["closingMps"] or 0))
    a = pedal_acceleration(v, t)
    if a > 2.5:
        return
    ceiling = following_speed_after_step(v, g, u, 0.2)
    demand = min(a + 1.1, 3.55, (ceiling - v) * 5, (cap - v) * 5)
    if demand <= a + 0.2:
        return
    requested = v + demand / (2.4 if demand >= 0 and v + demand / 2.4 >= 5 else 1.2)
    offer = math.floor(100 * min(requested, cap)) / 100
    step = pedal_acceleration(v, offer)
    if step <= a + 0.15 or step > a + 1.13 or v + 0.2 * step > ceiling + 0.001 or offer <= t:
        return
    if flow:
        return a, step, offer, *flow_room(v, g, u, cap, step)
    # Keep steady following untouched. Also check range and speed errors together.
    limit = following_speed_after_step(v, g - 0.5, max(0.0, u - 0.5), 0.2)
    use = (
        v > 3.5
        and g >= 2.7 + 1.4 * v
        and (u < v - 0.75 or a < -0.35 or a > 1.0)
        and v + 0.2 * step <= limit
    )
    return a, step, offer, limit, use


def features(packet, scene, base):
    q = packet["vision"]
    v = packet["vehicle"]["wheelSpeedMps"]
    g = q["frontGapM"]
    u = max(0.0, v - (q["closingMps"] or 0))
    cap = packet["routeEstimate"]["curveSpeedMph"] * 0.44704
    t = scene["plans"][1]["targetMps"]
    m, w = q["mainLead"], q["wideLead"]
    both = bool(m and w and abs(m["gapM"] - g) < 1 and abs(w["gapM"] - g) < 1)
    k = next((a for a in (m, w) if a and abs(a["gapM"] - g) < 0.4), {})
    ix = k.get("trackId")
    lead = next(
        (
            a
            for a in packet["surround"]["tracks"]
            if a["id"] == ix and a["ageS"] <= 0.21 and -3 < a["forwardM"] < 55 and abs(a["rightM"]) < 12
        ),
        {},
    )
    body = lead.get("body") or {}
    projected = body.get("center", [0, 0])
    j = scene["junction"]
    return np.r_[
        base,
        g - 2.7 - v * 1.4,
        u - v,
        v - t,
        cap - t,
        cap - v,
        both,
        ix is not None,
        lead.get("relativeForwardMps") or 0.0,
        abs(lead.get("relativeRightMps") or 0.0),
        body.get("cameraCount", 0),
        abs(projected[0]),
        projected[1] - g,
        body.get("boxIoU", 0.0),
        float(bool(j and abs(j["distanceM"]) < 20)),
        q["openingTrace"] or 0,
    ]


def recheck(model, planner, prior, packet, scene, harness, jpeg):
    flow = isinstance(model, dict)
    action = propose(packet, scene, flow=flow)
    if not action or not action[-1]:
        return
    _, _, offer, limit, _ = action
    base = camera.image_features(
        *camera.crop(jpeg), packet["vision"], packet["vehicle"], scene["plans"][1]["path"]
    )
    score = camera.probability(model["flow"] if flow else model, features(packet, scene, base))
    if score > (FLOW_THRESHOLD if flow else 0.65):
        camera.sweep(
            planner,
            prior,
            packet,
            scene,
            harness,
            offer,
            limit,
            score,
            "moving flow" if flow else "rolling visual reserve",
        )
