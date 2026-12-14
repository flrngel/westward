"""A bounded pairwise residual for D1's crawl and through logits in a moving queue."""

import hashlib
import math

import numpy as np
from safetensors import safe_open

from .cruise import following_speed_after_step
from .trajectory_planner import pedal_acceleration

FILE = "queue-departure.safetensors"
WIDTH = 11
BOUND = math.log(1.5)


def meta(parent):
    return {
        "schema": "westward-queue-departure-v1",
        "base": hashlib.sha256(parent.read_bytes()).hexdigest(),
    }


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["beta"]:
            raise ValueError("Different D1 base weights")
        b = f.get_tensor("beta")
    if b.shape != (WIDTH,) or not np.isfinite(b).all():
        raise ValueError("Invalid departure fit")
    return tuple(map(float, b))


def features(s):
    choices = s["feasiblePaths"]
    if not {"creep", "yield", "proceed"} <= set(choices) or set(choices) - {
        "yield",
        "creep",
        "proceed",
        "follow",
        "keep_right",
    }:
        return
    b = s["vehicle"]
    v = b["wheelSpeedMps"]
    road = s["road"]
    t = s["temporal"]
    target = choices["proceed"]["targetMph"] * 0.44704
    gap = t["frontGapM"]
    closing = t["closingMps"]
    line = road["plannedStopLineAheadM"]
    if (
        not 0 <= v <= 7
        or b["gear"] != "D"
        or target < 1.65
        or gap is None
        or closing is None
        or road["signalForOurApproach"] in ("red", "amber")
        or road["visibleCrosswalk"]
        or road["occludedSides"]
        or road["constraint"]
        or line is not None
        and line < max(15.0, v * 3.0)
        or any(
            a["kind"] not in ("car", "truck", "bus")
            and ((abs(a["rightForwardM"][0]) < 5 and a["rightForwardM"][1] > -4) or a["conflictsWith"])
            for a in s["nearbyRoadUsers"]
        )
    ):
        return
    # Do not condition a start on the previous controller already
    # accelerating. Accumulate evidence of an opening across decisions.
    history = [q for q in t["recent"] if 0.35 <= q["secondsAgo"] <= 1.8 and q["gapM"] is not None]
    change = [(gap - q["gapM"]) / q["secondsAgo"] for q in history]
    return np.array(
        [
            1.0,
            v / 5.0,
            np.clip((target - v) / 3.0, -1.0, 1.0),
            np.clip(-closing / 3.0, -1.0, 1.0),
            np.clip((gap - 2.7 - 1.2 * v) / 8.0, -1.0, 1.0),
            bool(history),
            np.clip(min(change, default=0.0) / 3, -1.0, 1.0),
            min([v, *[q["speedMph"] * 0.44704 for q in history]]) / 4,
            float(v < 0.6),
            road["clearingIntersection"],
            road["signalForOurApproach"] == "green",
        ]
    )


def eligible(s):
    x = features(s)
    if x is None:
        return
    b, temporal = s["vehicle"], s["temporal"]
    v = b["wheelSpeedMps"]
    gap = temporal["frontGapM"]
    c = temporal["closingMps"]
    target = s["feasiblePaths"]["proceed"]["targetMph"] * 0.44704
    if (
        c > -0.4
        or gap < max(5.0, 2.7 + 1.2 * v)
        or target < v + 0.4
        or following_speed_after_step(v, gap, 0.0, 0.2) < v + 0.2 * pedal_acceleration(v, target)
    ):
        return
    return x


def adjust(names, s, prior, beta):
    if names[int(np.argmax(prior))] != "creep":
        return prior
    x = eligible(s)
    if x is None:
        return prior
    p = np.asarray(prior, dtype=float).copy()
    i, j = names.index("proceed"), names.index("creep")
    odds = p[i] / max(1.0e-9, p[j]) * math.exp(np.clip(x @ beta, 0.0, BOUND))
    total = p[i] + p[j]
    p[i] = total * odds / (1.0 + odds)
    p[j] = total - p[i]
    # A departure comparison must never activate an unrelated option.
    return p if names[int(np.argmax(p))] == "proceed" else prior
