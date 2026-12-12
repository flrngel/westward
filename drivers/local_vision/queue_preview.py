"""Estimate the next pedal demand from the observed response of a moving traffic queue."""

import hashlib
from copy import deepcopy

import numpy as np
from safetensors import safe_open

from .cruise import following_speed_after_step
from .trajectory_planner import pedal_acceleration

FILE = "queue-preview.safetensors"
SCHEMA = "westward-queue-preview-v1"
SIZE = 23


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["beta"]:
            raise ValueError("Incompatible queue preview")
        beta = f.get_tensor("beta")
    if beta.shape != (SIZE,) or not np.isfinite(beta).all():
        raise ValueError("Invalid queue response coefficients")
    return tuple(beta.tolist())


def observation(packet, scene):
    plan = scene["plans"][1]
    b = packet["vehicle"]
    vis = packet["vision"]
    g = vis["frontGapM"]
    v = b["wheelSpeedMps"]
    cap = packet["routeEstimate"]["curveSpeedMph"] * 0.44704
    c = vis["closingMps"]
    a0 = b["longitudinalAccelMps2"]
    t = plan["targetMps"]
    if (
        plan["name"] != "proceed"
        or not plan["allowed"]
        or plan["targetLaneSide"]
        or plan["conflict"]
        or "turnApexAheadM" in plan
        or scene["rule"]
        or scene["stopPositionM"] is not None
        or scene["occludedSides"]
        or scene["signal"]["aspect"] in ("amber", "red")
        or packet["surround"]["cornerHazard"]
        or scene.get("inboundReserve")
        or "laneEndAheadM" in scene
        or plan["indicator"] != "off"
        or b["gear"] != "D"
        or any(
            k in plan
            for k in (
                "paceEvidence",
                "reserveGain",
                "pedalPreview",
                "arcLead",
                "releaseEvidence",
                "corridorEvidence",
                "receivingLimitMps",
                "meetingEstimate",
            )
        )
    ):
        return
    if (
        not 0.35 <= v <= min(16, cap - 0.15)
        or not g
        or not 3.5 <= g <= 29
        or t <= v + 0.1
        or c is None
        or v - c < 0.75
        or c > 1
        or vis["rangeAcquired"]
        or vis["rearBrakeFaces"]
        or vis["trackedRearPanel"]
        or vis["provisionalRange"]
        or not vis["rangeObserved"]
        or abs(b["yawRateDegS"]) > 10
        or any(
            a["kind"] not in ("car", "truck", "bus") and abs(a["at"][0]) < 5 and -2 < a["at"][1] < g + 8
            for a in scene["actors"]
        )
    ):
        return
    cur = pedal_acceleration(v, t)
    if cur >= 3.3:
        return
    m, w = vis["mainLead"], vis["wideLead"]
    both = all(z and abs(z["gapM"] - g) < 0.5 for z in (m, w))
    track = next(
        (
            z
            for z in packet["surround"]["tracks"]
            if m
            and m.get("trackId") == z["id"]
            and z.get("body")
            and -3 < z["forwardM"] < 55
            and abs(z["rightM"]) < 12
        ),
        None,
    )
    z = track.get("relativeForwardMps") if track else None
    confirmed = (
        z is not None
        and z + v > 0.75
        and abs(z + c) < 1.5
        and track["body"].get("cameraCount", 0) >= 2
        and not track["ageS"]
        and not track.get("cycleAmbiguous")
    )
    ref = min(v - c, z + v) if confirmed else 0.0
    static = (following_speed_after_step(v, g - 0.3, 0, 0.2) - v) / 0.2
    hi = (following_speed_after_step(v, g - 0.3, max(0.0, ref - 0.5), 0.2) - v) / 0.2
    brake = bool(vis["rearLampHousings"])
    cross = bool(scene["crosswalk"])
    junction = bool(scene.get("junction") and abs(scene["junction"]["distanceM"]) < 20)
    feat = np.clip(
        [
            1.0,
            cur / 2,
            (cur - a0) / 2,
            v / 8,
            (g - 2.7) / max(2, v),
            float(t >= 5),
            min(c, 2.0),
            cap / 12,
            (cap - v) / 6,
            min(2, static - cur),
            both,
            confirmed,
            cross,
            junction,
            abs(b["yawRateDegS"]) / 8,
            abs(b["pitchDeg"]) / 4,
            vis["openingTrace"],
            brake,
            scene["signal"]["aspect"] == "green",
            max(0, a0) / 2,
            max(0, cur - a0) / 2,
            abs(c),
            max(0, cur - 2),
        ],
        -2,
        2,
    )
    # Increasing demand requires a visibly opening queue and room to brake.
    # Retain the signed controller demand and the original speed target.
    upper = 0.0
    if (
        c <= -0.25
        and g >= 2.7 + 1.2 * v
        and a0 >= -0.5
        and not brake
        and both
        and cur <= 2.75
        and hi >= cur + 0.2
        and v <= 8
        and not cross
    ):
        upper = min(1.25, min(3.55, hi, (t - v) * 3.9) - cur)
    return feat, cur, max(0.0, upper)


def propose(e, beta):
    feat, cur, extra = e
    delta = max(-min(cur, 0.95), min(extra, float(feat @ beta)))
    return cur + delta if abs(delta) > 0.15 else None


def apply(weights, planner, prior, packet, scene, harness):
    e = observation(packet, scene)
    requested = propose(e, weights) if e else None
    if requested is None:
        return
    base = scene["plans"][1]
    trial = deepcopy(planner)
    trial.restore(prior)
    checked = trial.plan(
        packet,
        harness.route,
        harness.ground,
        harness.crossing,
        harness.edges,
        harness.time,
        False,
        harness.vectors,
        first_response=requested,
    )
    p = checked["plans"][1]
    if (
        p["allowed"]
        and not p["conflict"]
        and not checked["rule"]
        and checked["stopPositionM"] is None
        and p.get("queuePreviewMps2") == requested
        and all(p[k] == base[k] for k in ("name", "targetMps", "indicator", "path", "targetLaneSide"))
    ):
        scene["plans"][1] = p
