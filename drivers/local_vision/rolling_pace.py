"""Through-traffic pace inferred from successive teacher wheel speeds and current camera evidence."""
import hashlib
import math

import numpy as np
from safetensors import safe_open

from .corridor_motion import features
from .cruise import following_speed_after_step, stopping_speed

FILE = "through-pace.safetensors"
SCHEMA = "westward-through-pace-v1"


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != dict(schema=SCHEMA,base=hashlib.sha256(parent.read_bytes()).hexdigest()):
            raise ValueError("Different maneuver head for through-traffic pace")
        m = {k:f.get_tensor(k) for k in f.keys()}
    if set(m) != {"forest","offset","parameters","confidence","roots","threshold"} or not all(np.isfinite(t).all() for t in m.values()):
        raise ValueError("Invalid through-traffic pace parameters")
    return m


def infer(m, x):
    x = np.asarray(x, dtype=np.float32)
    y, rate, _ = m["parameters"]
    for root in m["offset"]:
        i = root
        while True:
            left, right, col, split, leaf = m["forest"][i]
            if left < 0:
                y += rate * leaf
                break
            i = root + int(left if x[int(col)] <= split else right)
    return float(y)


def confidence(m, x):
    z = infer(dict(forest=m["confidence"], offset=m["roots"], parameters=m["threshold"]), x)
    return 1. / (1. + math.exp(-max(-40.,min(40.,z))))


def observation(o, s):
    q = s["plans"][1]
    vis = o["vision"]
    gap = vis["frontGapM"]
    v = o["vehicle"]["wheelSpeedMps"]
    if not (q["name"] == "proceed" and q["allowed"] and q["targetMps"] > 1.25
            and not q["conflict"] and q["indicator"] == "off" and not q.get("targetLaneSide")
            and not s["rule"] and not s["occludedSides"] and not s["crosswalk"]
            and s["stopPositionM"] is None and not o["surround"]["cornerHazard"]
            and "laneEndAheadM" not in s and "turnApexAheadM" not in q
            and s["signal"]["aspect"] not in ("red","amber")
            and gap and 4 < gap < 29 and 2 < v < 18 and vis["closingMps"] is not None):
        return
    x = features(o, s)
    if x is None:
        return
    lead = max(0., v - vis["closingMps"])
    cap = o["routeEstimate"]["curveSpeedMph"] * .44704
    reserve = following_speed_after_step(v, gap, lead, .2)
    ceiling = min(cap, reserve, stopping_speed(gap, lead), max(0., (gap-2.7)/1.15))
    # Retain all braking, vulnerable road user and close-range warnings.
    if (not vis["rangeObserved"] or vis["provisionalRange"] or vis["rangeAcquired"]
            or vis["rearBrakeFaces"] or vis["trackedRearPanel"] or vis["rearLampHousings"]
            or lead < 1.5 or (vis["timeToContactS"] is not None and 0 < vis["timeToContactS"] <= 2.8)
            or any(a["kind"] not in ("car","truck","bus") and abs(a["at"][0]) < 4
                   and -2 < a["at"][1] < gap+6 for a in s["actors"])):
        ceiling = 0.
    return np.r_[x, q["targetMps"]-v, reserve-v, gap-2.7-1.25*v, lead-v], ceiling


def supported(x, prob, cut):
    # A second acceleration burst on a car already pulling away represents
    # a different speed profile from the steady followers in the demonstrations.
    return abs(x[4]) < 1.8 and prob >= cut


def project(v, target, ceiling, delta, fraction):
    if ceiling <= target + .08:
        return target
    desired = min(v + delta, ceiling, target + 2.4)
    return target + fraction * max(0., desired-target)
