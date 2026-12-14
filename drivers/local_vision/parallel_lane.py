"""D1 pass-vs-stay residual from paired arrival times with camera-visible receiving traffic."""

import math

import numpy as np

from .passing_cost import THROUGH


def candidate(names, p, state, geometry):
    winner = names[int(np.argmax(p))]
    shifts = [k for k in names if k.startswith("change_")]
    if winner not in THROUGH or len(shifts) != 1 or shifts[0] not in geometry:
        return
    n = shifts[0]
    proposed = state["feasiblePaths"][n]
    lane = geometry[n]
    road = state["road"]
    closing = state["temporal"]["closingMps"]
    if (
        not proposed.get("overtake")
        or proposed["fasterTrafficApproachingFromBehind"]
        or road.get("merging")
        or road["signalForOurApproach"] in ("red", "amber")
        or lane["endsNearSignal"]
        or lane["travelSeconds"] < 30
        or closing is None
        or closing < 0
    ):
        return
    v = state["vehicle"]["wheelSpeedMps"]
    side = 1 if n == "change_right" else -1
    # Added veto, independent of the planner's full swept-body and rear tests.
    for actor in state["nearbyRoadUsers"]:
        pos = actor.get("bodyCenterM") or actor["rightForwardM"]
        x, z = pos
        if 1.5 < side * x < 5.5 and 0 < z <= 3 * v + 8:
            return
    a, b = names.index(winner), names.index(n)
    x = np.array([1.0, math.log(lane["travelSeconds"] / 60.0), (9.0 - v) / 4])
    return a, b, x, math.log(max(1e-8, p[b]) / max(1e-8, p[a]))


def adjust(names, p, state, geometry, weights):
    options = candidate(names, p, state, geometry)
    if options is None:
        return p
    a, b, x, z = options
    adjusted = z + min(1.0, max(0.0, float(x @ weights[:3])))
    if adjusted < weights[3]:
        return p
    out = np.array(p, dtype=float)
    mass = p[a] + p[b]
    out[b] = mass / (1 + math.exp(-adjusted))
    out[a] = mass - out[b]
    return out if np.argmax(out) == b else p
