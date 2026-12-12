"""Learn a bounded D1 preference for a checked approach before a complete stop."""

import hashlib
import math

import numpy as np
from safetensors import safe_open

from .cruise import following_speed_after_step
from .maneuver_features import WEIGHTS
from .trajectory_planner import pedal_acceleration

CHOICE = "slow_for_traffic"
FILE = "checked-roll.safetensors"
SCHEMA = "westward-checked-roll-v1"
WIDTH = 7
BOUND = math.log(1.4)


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256((parent / WEIGHTS).read_bytes()).hexdigest()}


def load(path):
    if not (path / FILE).exists():
        return
    with safe_open(path / FILE, framework="numpy") as f:
        if f.metadata() != meta(path) or list(f.keys()) != ["beta"]:
            raise ValueError("Wrong D1 rolling preference parent")
        beta = f.get_tensor("beta")
    if beta.shape != (WIDTH,) or not np.isfinite(beta).all():
        raise ValueError("Invalid D1 rolling preference")
    return beta


def applicable(s):
    opts = s["feasiblePaths"]
    if not (CHOICE in opts and "yield" in opts and set(opts) <= {"yield", "creep", CHOICE}):
        return False
    b, t, r = s["vehicle"], s["temporal"], s["road"]
    p = opts[CHOICE]
    v = b["wheelSpeedMps"]
    g = t["frontGapM"]
    c = t["closingMps"]
    target = p["targetMph"] * 0.44704
    ttc = t["timeToContactS"]
    if (
        not p.get("brakeReserveAfterS")
        or v < 1
        or target < v - 0.8
        or b["gear"] != "D"
        or r["visibleCrosswalk"]
        or r["occludedSides"]
        or r["plannedStopLineAheadM"] is not None
        or r["signalForOurApproach"] in ("red", "amber")
        or ttc is not None
        and ttc < 2.5
    ):
        return False
    if g is not None and (
        c is None
        or g < 2.7 + 1.1 * v
        or following_speed_after_step(v, g, max(0, v - c), 0.2) < v + 0.2 * pedal_acceleration(v, target)
    ):
        return False
    for a in s["nearbyRoadUsers"]:
        if a["kind"] not in ("car", "truck", "bus") and (
            a["conflictsWith"] or abs(a["rightForwardM"][0]) < 5
        ):
            return False
    return any("proceed" in a["conflictsWith"] for a in s["nearbyRoadUsers"])


def features(s):
    if not applicable(s):
        return
    p = s["feasiblePaths"][CHOICE]
    v = s["vehicle"]["wheelSpeedMps"]
    g = s["temporal"]["frontGapM"]
    delta = p["targetMph"] * 0.44704 - v
    if p["brakeReserveAfterS"] != 0.5 or delta < 1.25:
        return
    return np.array(
        [
            1.0,
            (delta - 1.25) / 0.55,
            min(1.0, v / 12.0),
            float(g is None),
            min(1.0, max(0.0, ((g or 0) - 2.7 - 1.2 * v) / 15.0)),
            s["road"]["location"] == "road segment",
            s["temporal"]["previousManeuver"] == "proceed",
        ]
    )


def adjust(names, s, prior, weights):
    if CHOICE not in names or names[np.argmax(prior)] == CHOICE:
        return prior
    x = features(s)
    if x is None:
        return prior
    i, j = int(np.argmax(prior)), names.index(CHOICE)
    boost = min(BOUND, float(x @ weights))
    if boost <= 0 or prior[j] * math.exp(boost) <= prior[i]:
        return prior
    out = np.array(prior, dtype=float)
    shifted = prior[j] * math.exp(boost)
    out[i] = (prior[i] + prior[j]) * prior[i] / (prior[i] + shifted)
    out[j] = prior[i] + prior[j] - out[i]
    return out if np.argmax(out) == j else prior
