"""A paired time preference for a D1 pass beside a moving camera track."""

import math

import numpy as np

from .passing_cost import THROUGH


def candidate(names, p, s, geometry, *, deploy=True):
    road = s["road"]
    j = names[int(np.argmax(p))]
    shifts = [n for n in names if n.startswith("change_")]
    if j not in THROUGH or len(shifts) != 1 or shifts[0] not in geometry:
        return
    n = shifts[0]
    plan = s["feasiblePaths"][n]
    lane = geometry[n]
    if (
        not plan.get("overtake")
        or lane.get("unmarkedTaper")
        or lane["travelSeconds"] < 10
        or plan["fasterTrafficApproachingFromBehind"]
        or road.get("merging")
        or road["signalForOurApproach"] in ("red", "amber")
    ):
        return
    temporal = s["temporal"]
    v = s["vehicle"]["wheelSpeedMps"]
    c = temporal.get("closingMps")
    gap = temporal.get("frontGapM")
    if c is None or c <= 0 or gap is None or v < 4:
        return
    side = 1 if n == "change_right" else -1
    lead = []
    for actor in s["nearbyRoadUsers"]:
        x, z = actor.get("bodyCenterM") or actor["rightForwardM"]
        if 1.5 < side * x < 5.5 and 0 < z <= 4 * v + 6:
            return
        if abs(x) < 1.8 and z > 0 and actor["kind"] in ("car", "truck", "bus"):
            lead.append((z, (actor.get("evidence") or {}).get("motionMps")))
    if not lead:
        return
    z, motion = min(lead, key=lambda pair: pair[0])
    if not motion or motion[1] <= 1 or not 1 < z - gap < 8:
        return
    observed = [
        (v + r["speedMph"] * 0.44704) / 2 + (gap - r["gapM"]) / r["secondsAgo"]
        for r in temporal["recent"]
        if r.get("gapM") is not None and 0.3 < r["secondsAgo"] <= 2
    ]
    if len(observed) < 2:
        return
    flow = float(np.median(observed))
    if flow <= 1 or abs(flow - motion[1]) > 3 or (deploy and min(flow, motion[1]) > v and gap < 1.5 * v):
        return
    a, b = names.index(j), names.index(n)
    # Require both velocity estimates to support a slow queue. Avoid rewarding
    # tight following at high closing rates.
    x = np.array([1.0, (10 - max(flow, motion[1])) / 4, min(1.0, gap / v - 1.5), (2 - c) / 3])
    return a, b, x, math.log(max(1e-8, p[b]) / max(1e-8, p[a]))


def adjust(names, p, s, geometry, beta):
    options = candidate(names, p, s, geometry)
    if options is None:
        return p
    a, b, x, log_odds = options
    updated = log_odds + np.clip(x @ beta, 0.0, 1.0)
    if updated < 0.25:
        return p
    out = np.array(p, dtype=float)
    mass = out[a] + out[b]
    out[a] = mass / (1 + math.exp(updated))
    out[b] = mass - out[a]
    return out if np.argmax(out) == b else p
