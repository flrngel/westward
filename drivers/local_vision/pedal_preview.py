"""Temper renewed throttle when a sustained instructor response is smaller."""

import hashlib
import math
from copy import deepcopy

from safetensors import safe_open

from . import trailing_response
from .cruise import following_speed_after_step
from .trajectory_planner import pedal_acceleration

FILE = "pedal-preview.safetensors"
SCHEMA = "westward-pedal-preview-v1"
SIZE = 16


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return None
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["beta"]:
            raise ValueError("Incompatible pedal preview")
        w = f.get_tensor("beta")
    if w.shape != (SIZE,) or not all(math.isfinite(z) for z in w):
        raise ValueError("Invalid pedal preview weights")
    return tuple(map(float, w))


def reading(packet, scene, *, reference=None):
    """Use the reference pedal law when labelling older camera recordings."""
    p = scene["plans"][1]
    b = packet["vehicle"]
    vis = packet["vision"]
    v = b["wheelSpeedMps"]
    tg = p["targetMps"]
    a = b["longitudinalAccelMps2"]
    g = vis["frontGapM"]
    c = vis["closingMps"]
    line = scene["stopPositionM"]
    delta = tg - v
    if not (
        p["name"] in ("proceed", "approach_stop")
        and p["allowed"]
        and 0.03 < delta < 4.45
        and 0 <= v < 17.8
        and tg > 1.25
        and p["indicator"] == "off"
        and not p["targetLaneSide"]
        and "turnApexAheadM" not in p
        and "stopBeforeM" not in p
        and b["gear"] == "D"
        and not (
            scene["occludedSides"]
            or packet["surround"]["cornerHazard"]
            or scene.get("inboundReserve")
            or scene["rule"]
            or vis["rearBrakeFaces"]
            or vis["trackedRearPanel"]
            or "laneEndAheadM" in scene
        )
        and scene["signal"]["aspect"] not in ("amber", "red")
        and (line is None or line > 18)
        and g is not None
        and c is not None
        and vis["rangeObserved"]
        and not vis["rangeAcquired"]
        and not vis["provisionalRange"]
    ):
        return
    if any(
        (r["kind"] not in ("car", "bus", "truck") or r.get("cycleAmbiguous"))
        and abs(r["at"][0]) < 5
        and -3 < r["at"][1] < max(15, 3 * v + 6)
        for r in scene["actors"]
    ):
        return
    gain = p.get("reserveGain")
    if reference is not None:
        gain = None
        if p["name"] == "proceed" and not scene["crosswalk"] and tg >= 5 and line is None:
            gain = trailing_response.smooth_gain(reference, a, v, tg, vis)
    cur = pedal_acceleration(v, tg, reserve_gain=gain)
    ceiling = min(3.55, 3.95 * delta, (following_speed_after_step(v, g - 0.15, 0.0, 0.2) - v) / 0.2)
    if ceiling < cur + 0.03:
        return
    x = [
        1.0,
        v / 10.0,
        a / 3.55,
        max(0.0, a) / 3.55,
        min(1.0, delta),
        cur / 3.55,
        delta / 3,
        float(tg < 5),
        float(line is not None),
        float(bool(trailing_response.confirmed(vis))),
        min(1.0, g / 16.0),
        max(-1.0, min(1.0, c / 4.0)),
        float(c < 0),
        min(1.0, abs(b["yawRateDegS"]) / 8.0),
        float(g > 30),
        float(bool(scene["crosswalk"])),
    ]
    return x, cur, delta, g


def correction(e, w):
    x, cur, delta, g = e
    if g >= 30 or (x[7] and x[2] * 3.55 > cur and x[12]):
        return
    change = sum(a * b for a, b in zip(x, w, strict=True))
    demand = max(0.8 * delta, cur - 0.85, cur + change)
    if demand < cur - 0.05:
        return demand / delta


def apply(weights, planner, prior, packet, scene, harness):
    base = scene["plans"][1]
    if any(
        k in base
        for k in (
            "paceEvidence",
            "arcLead",
            "releaseEvidence",
            "originalBendMps",
            "corridorEvidence",
            "opticalDepartureLimitMps",
        )
    ):
        return
    e = reading(packet, scene)
    gain = correction(e, weights) if e else None
    if gain is None:
        return
    # A smaller acceleration can expose a different side or rear conflict.
    # Re-evaluate every step at the proposed response before showing D1.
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
        preview_gain=gain,
    )
    p = checked["plans"][1]
    if (
        p["allowed"]
        and not p["conflict"]
        and p.get("reserveGain") == gain
        and not checked["rule"]
        and checked["stopPositionM"] == scene["stopPositionM"]
        and all(base[k] == p[k] for k in ("name", "path", "targetMps", "indicator", "targetLaneSide"))
    ):
        scene["plans"][1] = {
            **p,
            "pedalPreview": {"originalDemandMps2": e[1], "adjustedDemandMps2": gain * e[2]},
        }
