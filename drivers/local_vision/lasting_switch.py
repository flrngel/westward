"""Conditional lane comparisons from D1 and multi-view approach evidence in either receiving lane."""

import math
import numpy as np
from .lane_decisions import actions, vector

SCHEMA = "westward-reciprocal-lane-return-v1"


def observation(name, state, h, p, n, m):
    base = vector(name, state, h, p, n, m)
    v = state["vehicle"]["wheelSpeedMps"]
    tr = state["nearbyRoadUsers"]
    direction = 1 if name == "change_right" else -1
    bins = []
    for lateral in (0.0, direction * 3.3):
        for sign in (-1, 1):
            obs = []
            for a in tr:
                x, z = a.get("bodyCenterM") or a["rightForwardM"]
                ev = a.get("evidence") or {}
                vel = ev.get("motionMps")
                if sign * z <= 0 or abs(x - lateral) > 2.6 or abs(z) > 65:
                    continue
                closing = sign * (v - vel[1]) if vel is not None else 0.0
                obs.append(
                    (
                        abs(z),
                        closing,
                        ev.get("geometryWeight", 0),
                        a["relation"] == "crossing path",
                    )
                )
            if obs:
                distance, closing, confidence, cross = min(obs)
                bins.extend(
                    [
                        1.0,
                        distance,
                        closing,
                        distance / max(0.5, closing),
                        confidence,
                        float(cross),
                    ]
                )
            else:
                bins.extend([0.0, 65.0, 0.0, 80.0, 0.0, 0.0])
    for j in range(3, len(bins), 6):
        bins[j] = min(80.0, bins[j])
    road = state["road"]
    sig = road["signalForOurApproach"]
    path = state["feasiblePaths"][name]
    return np.r_[
        base,
        bins,
        len(road["occludedSides"]),
        float(road["visibleCrosswalk"]),
        float(sig == "green"),
        float(sig in ("red", "amber")),
        min(
            80.0,
            max(
                0.0,
                road["stopLineAheadM"]
                if road.get("stopLineAheadM") is not None
                else 80.0,
            ),
        ),
        bool(path.get("fasterTrafficApproachingFromBehind")),
        bool(path.get("overtake")),
    ]


def validate(m):
    w = m["switchWeights"]
    d = len(m["mean"])
    if (
        w.ndim != 3
        or w.shape[0] < 2
        or w.shape[1:] != (d + 1, 3)
        or m["scale"].shape != (d,)
        or min(m["scale"]) <= 0
        or m["basis"].shape != (len(m["center"]), len(m["spread"]))
        or len(m["limits"]) != 3
        or any(not np.isfinite(v).all() for v in m.values())
    ):
        raise ValueError("Invalid reciprocal lane checkpoint")


def predict(n, h, s, p, m):
    from .lane_decisions import actions

    through, shifts = actions(n, s)
    old = n[int(np.argmax(p))]
    if not through or not shifts or old not in (*through, *shifts):
        return p
    forward = max(through, key=lambda k: p[n.index(k)])
    risk, threshold, margin = m["limits"]
    best = None
    for shift in shifts:
        if old not in through and old != shift:
            continue
        direction = 1 if old in through else -1
        alt = shift if direction == 1 else forward
        xx = observation(shift, s, h, p, n, m)
        x = np.r_[1.0, np.clip((xx - m["mean"]) / m["scale"], -4, 4)]
        raw = x @ m["switchWeights"]
        prob = 1 / (1 + np.exp(-np.clip(raw, -25, 25)))
        win = prob[:, 0] if direction == 1 else 1 - prob[:, 0]
        receiver = prob[:, 1 if direction == 1 else 2]
        if (
            np.min(win) < threshold
            or np.max(receiver) > risk
            or np.mean(win) - np.std(win) < margin
        ):
            continue
        lower = np.min(win) - 0.3 * np.max(receiver)
        if best is None or lower > best[0]:
            best = lower, alt
    if best is None:
        return p
    i, j = n.index(old), n.index(best[1])
    res = np.asarray(p, "f8").copy()
    res[i], res[j] = res[j], res[i]
    return res
