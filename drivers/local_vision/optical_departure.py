"""Resolve rolling queue starts using image expansion and two-camera range history."""

import hashlib
import math

import numpy as np
from safetensors import safe_open

from .cruise import following_speed_after_step

FILE = "optical-departure.safetensors"
SCHEMA = "westward-optical-departure-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["weights"]:
            raise ValueError("Incorrect optical departure parent")
        w = f.get_tensor("weights")
    if w.shape != (12,) or not np.isfinite(w).all() or not all(0 < r < 2 for r in w[-2:]):
        raise ValueError("Invalid departure model")
    return tuple(map(float, w))


def point(now, obs, s):
    vi = obs["vision"]
    v = obs["vehicle"]["wheelSpeedMps"]
    g = vi["frontGapM"]
    main, wide = vi["mainLead"], vi["wideLead"]
    if not (
        main
        and wide
        and main.get("trackId") is not None
        and main.get("trackId") == wide.get("trackId")
        and g
        and 1.5 < g < 6
        and 0 <= v < 1.5
    ):
        return
    a = next((a for a in s["actors"] if a["id"] == main["trackId"]), None)
    if (
        not a
        or not a["forecast"]
        or a["ageS"]
        or a["kind"] not in ("car", "truck", "bus")
        or a.get("cycleAmbiguous")
    ):
        return
    b = a.get("observedFootprint", a["footprint"])
    if (b.get("boxIoU") or 0) < 0.65 or (b.get("cameraCount") or 0) < 2:
        return
    size = [*main["imageBox"][2:], *wide["imageBox"][2:]]
    if min(size) <= 0:
        return
    x, z = b["center"]
    return [now, a["id"], x, z, a["forecast"][0][1] - a["at"][1], *size]


def observe(now, obs, s, h):
    p = point(now, obs, s)
    if not p:
        return [], None
    if h and (h[-1][1] != p[1] or abs(now - h[-1][0] - 0.2) > 0.001):
        h = []
    h = h[-2:] + [p]
    vi = obs["vision"]
    v = obs["vehicle"]["wheelSpeedMps"]
    g = vi["frontGapM"]
    line = s["signal"]["mappedLineM"]
    path = s["plans"][1]
    if (
        len(h) < 3
        or abs(p[2]) > 0.95
        or g < 3.0
        or vi["rearBrakeFaces"]
        or path["reason"] != "standing queue"
        or path["name"] != "proceed"
        or s["signal"]["aspect"] in ("red", "amber")
        or (s["signal"]["aspect"] != "green" and line is not None and line < 65)
        or s["conflicts"]
        or s["crosswalk"]
        or s["occludedSides"]
        or s["rule"]
        or s["stopPositionM"] is not None
        or obs["surround"]["cornerHazard"]
        or any(
            a["kind"] not in ("car", "truck", "bus") and abs(a["at"][0]) < 4 and -4 < a["at"][1] < 14
            for a in s["actors"]
        )
    ):
        return h, None
    first, prev, cur = h
    # Convert fractional shrinkage to forward velocity. Pair the four
    # independent box dimensions with range change at two time scales.
    angular = [(a - b) / a * (cur[3] - 1) / 0.4 + v for a, b in zip(first[5:], cur[5:], strict=True)]
    long = v + (cur[3] - first[3]) / 0.4
    short = v + (cur[3] - prev[3]) / 0.2
    lead = max(0.0, v - (vi["closingMps"] or 0.0))
    x = np.clip(
        [
            1,
            long,
            short,
            cur[4],
            lead,
            np.median(angular),
            np.median(angular[:2]),
            np.median(angular[2:]),
            abs(angular[0] - angular[1]),
            sorted(angular)[1],
        ],
        -2.5,
        3.5,
    )
    turn = obs["routeEstimate"].get("nextTurn")
    aligned = next(a for a in s["actors"] if a["id"] == p[1])
    yaw = aligned.get("observedFootprint", aligned["footprint"]).get("axisDeg")
    consistent = (
        v <= 0.5
        and g >= 3.5
        and long >= 0.4
        and short >= 0
        and x[5] >= 0.35
        and x[-1] > 0.2
        and all(not vi[k].get("clippedSide") for k in ("mainLead", "wideLead"))
        and yaw is not None
        and abs(math.sin(math.radians(yaw))) < 0.35
        and not (turn and turn["distanceM"] < 40)
    )
    return h, (x, bool(consistent))


def limit(data, obs, w):
    if data is None or not data[1]:
        return
    lower = float(data[0] @ w[:-2]) - w[-2]
    if lower < 0.6:
        return
    # Ask for at most walking pace while assuming the same observed
    # leader could stop immediately. Do not edit its forecast or range.
    v = obs["vehicle"]["wheelSpeedMps"]
    gap = obs["vision"]["frontGapM"] - w[-1]
    latency = 0.65 * 3.8
    stationary = math.sqrt(latency**2 + 7.6 * max(0.0, gap - 2.7)) - latency
    ceiling = min(1.2, lower, stationary, following_speed_after_step(v, gap, 0.0, 0.2))
    if ceiling < max(0.25, v):
        return
    return math.floor(100 * ceiling) / 100
