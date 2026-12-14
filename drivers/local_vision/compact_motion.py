"""Calibrated answer odds for the compressed D1 road context."""

import hashlib

import numpy as np
from safetensors import safe_open

from .compact_d1 import action
from .maneuver_features import WEIGHTS

FILE = "compact-motion.safetensors"
SCHEMA = "westward-d1-road-table-v1"
BRIEF_SCHEMA = "westward-d1-road-brief-v1"
MAX_SHIFT = 1.25


def meta(parent, brief=False):
    return {"schema": BRIEF_SCHEMA if brief else SCHEMA, "base": hashlib.sha256((parent / WEIGHTS).read_bytes()).hexdigest()}


def load(path):
    if not (path / FILE).exists():
        return
    with safe_open(path / FILE, framework="numpy") as saved:
        brief = saved.metadata() == meta(path, True)
        if not brief and saved.metadata() != meta(path):
            raise ValueError("Compact prompt has a different D1 parent")
        m = {k: saved.get_tensor(k) for k in saved.keys()}  # noqa: SIM118 - safe_open only implements keys()
    if (
        set(m) != {"visual", "beta", "threshold"}
        or m["visual"].ndim != 1
        or m["beta"].shape != (15,)
        or m["threshold"].shape not in ((1,), (3,), (4,))
        or not 0 <= m["threshold"][0] <= 1
        or not all(np.isfinite(a).all() for a in m.values())
    ):
        raise ValueError("Invalid compact D1 weights")
    if len(m["threshold"]) == 4 and m["threshold"][3] not in (1, 2):
        raise ValueError("Invalid road calibration mode")
    if len(m["threshold"]) >= 3 and tuple(m["threshold"][1:3]) not in WINDOWS:
        raise ValueError("Unsupported moving-traffic calibration")
    if brief:
        m["brief"] = True
    return m


WINDOWS = [(low, margin) for low in (2.0, 4.0, 6.0) for margin in (0.0, 1.0, 1.5)]


def supported(state, setting):
    """Use the original D1 prompt for low speed, imminent and complex decisions."""
    name = action(state)
    if not name:
        return False
    if len(setting) == 1:
        return True
    _, low, margin = setting[:3]
    v = state["vehicle"]["wheelSpeedMps"]
    history = state["temporal"]
    gap = history["frontGapM"]
    ttc = history["timeToContactS"]
    if len(setting) == 4 and name == "slow_for_traffic":
        # Mode 1 always reads the full state for traffic conflicts. Mode 2
        # permits the shorter D1 prompt only beyond both the 3 s sweep plus
        # one decision interval and the stationary-leader stopping reserve.
        if setting[3] != 2 or gap is None or gap <= 2.7 + 1.4 * v + v * v / (2 * 3.4):
            return False
        if ttc is not None and ttc <= 3.8:
            return False
    if (
        v < low
        or state["feasiblePaths"][name]["targetMph"] * 0.44704 < low
        or ttc is not None
        and 0 < ttc < 2
        or gap is not None
        and gap < 2.7 + margin * v
        or state["road"]["visibleCrosswalk"]
    ):
        return False
    if name == "approach_stop":
        return True
    if history["previousManeuver"] not in ("proceed", "slow_for_traffic", "approach_stop"):
        return False
    if name == "proceed" and gap is None and "forwardCorridor" not in state["road"]:
        return False
    return not any(
        a["kind"] not in ("car", "truck", "bus")
        and abs(a["rightForwardM"][0]) < 4
        and -2 < a["rightForwardM"][1] < 25
        for a in state["nearbyRoadUsers"]
    )


def features(hidden, state, p):
    name = action(state)
    if not name:
        raise ValueError("Ineligible compact decision")
    options = state["feasiblePaths"]
    paths = list(options)
    i = paths.index(name)
    j = paths.index("yield")
    z = np.log(max(1e-8, p[i]) / max(1e-8, p[j]))
    v = max(0.0, state["vehicle"]["wheelSpeedMps"])
    temporal = state["temporal"]
    gap = temporal["frontGapM"]
    closing = temporal["closingMps"]
    road = state["road"]
    surface = road["forwardStripSurface"]
    plan = options[name]
    meters = plan["inThreeSecondsM"][1]
    side = any(
        a["kind"] not in ("car", "truck", "bus")
        and -2 < a["rightForwardM"][1] < 18
        and abs(a["rightForwardM"][0]) < 4.5
        for a in state["nearbyRoadUsers"]
    )
    h = np.asarray(hidden, dtype=float)
    x = np.array(
        [
            1.0,
            name == "approach_stop",
            name == "slow_for_traffic",
            "creep" in options,
            np.clip(z, -2.0, 2.0) / 2,
            v / 12,
            min(1.0, gap / 20) if gap is not None else 1.0,
            np.clip(closing or 0, -5.0, 5.0) / 5.0,
            road["visibleCrosswalk"],
            side,
            surface[0]["evidenceWeight"] if surface else 0.0,
            plan["targetMph"] / 25,
            np.clip((meters - v * 3) / 8.0, -1, 1),
            temporal["previousManeuver"] == "yield",
            gap is None,
        ]
    )
    return h / max(1.0e-8, np.linalg.norm(h)), x, z, i, j


def read(hidden, state, p, model):
    h, x, z, i, j = features(hidden, state, p)
    # Keep the original pair mass. Other maneuvers keep their native D1 logits.
    shift = np.clip(h @ model["visual"] + x @ model["beta"], -MAX_SHIFT, MAX_SHIFT)
    out = np.array(p, dtype=float)
    mass = p[i] + p[j]
    out[i] = mass / (1 + np.exp(-z - shift))
    out[j] = mass - out[i]
    first, second = sorted(out, reverse=True)[:2]
    return out, bool(first - second < model["threshold"][0])
