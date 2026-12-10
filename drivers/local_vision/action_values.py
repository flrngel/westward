"""Compare longitudinal alternatives using the native D1 answer slot and their proposed motion."""

import hashlib
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .short_preference import physical

FILE = "longitudinal-choices.safetensors"
SCHEMA = "westward.d1-longitudinal-choices.v1"
NAMES = (
    "yield",
    "creep",
    "proceed",
    "slow_for_traffic",
    "follow",
    "approach_stop",
    "approach_crosswalk",
    "approach_junction",
)


def eligible(names):
    return "yield" in names and sum(n in NAMES for n in names) >= 2


def features(name, state, visual, prior):
    p = state["feasiblePaths"][name]
    category = [name == n for n in NAMES]
    x, z = p["inThreeSecondsM"]
    target = p["targetMph"] * 0.44704
    scene = state["road"]
    t = state["temporal"]
    gap = t.get("frontGapM")
    speed = max(0.0, state["vehicle"]["wheelSpeedMps"])
    group = [
        name == "yield",
        name == "creep",
        name in ("follow", "slow_for_traffic"),
        name.startswith("approach"),
        name == "proceed",
    ]
    context = np.asarray(
        [
            speed,
            min(45, gap if gap is not None else 45),
            float(gap is not None),
            np.clip(t.get("closingMps") or 0, -12, 12),
            float(bool(scene["constraint"])),
            float(scene["signalForOurApproach"] in ("red", "amber")),
            float(scene["signalForOurApproach"] == "green"),
            float(bool(scene["visibleCrosswalk"])),
            float(bool(scene.get("occludedSides"))),
            len(state["feasiblePaths"]),
        ],
        dtype="f4",
    )
    return np.r_[
        category,
        x,
        z,
        target,
        target - speed,
        float(p.get("fasterTrafficApproachingFromBehind", False)),
        np.clip(np.log(max(1e-8, prior)), -12, 0),
        physical(("yield", name), state),
        np.outer(group, np.r_[visual, context]).ravel(),
    ]


def probabilities(names, prior, adjustments):
    p = np.asarray(prior, dtype="f8")
    old = int(p.argmax())
    if names[old] not in NAMES or not eligible(names):
        return p
    ids = [i for i, n in enumerate(names) if n in NAMES]
    q = p.copy()
    z = np.log(np.maximum(1e-10, p[ids])) + np.asarray(adjustments)
    u = np.exp(z - z.max())
    q[ids] = u / u.sum() * p[ids].sum()
    # Never select a lateral maneuver on the strength of longitudinal labels.
    return q if names[int(q.argmax())] in NAMES else p


CONSENSUS_SCHEMA = "westward-longitudinal-seed-consensus-v1"


def vote(names, prior, x, weights, strength):
    if weights.ndim == 1:
        return probabilities(names, prior, strength * np.clip(x @ weights, -8, 8))
    scores = np.clip(x @ weights.T, -8, 8)
    rows = [probabilities(names, prior, strength * z) for z in scores.T]
    if len({int(np.argmax(p)) for p in rows}) != 1:
        return prior
    return np.mean(rows, axis=0)


class LongitudinalChoices:
    def __init__(self, directory: Path):
        with safe_open(directory / FILE, framework="numpy") as f:
            meta = f.metadata()
            if (
                meta["schema"] not in (SCHEMA, CONSENSUS_SCHEMA)
                or meta["parent"]
                != hashlib.sha256(
                    (directory / "maneuver-head.safetensors").read_bytes()
                ).hexdigest()
            ):
                raise ValueError(
                    "The choice model and its reference weights do not match"
                )
            self.data = {
                k: f.get_tensor(k)
                for k in (
                    "hiddenMean",
                    "basis",
                    "hiddenScale",
                    "mean",
                    "scale",
                    "weight",
                    "strength",
                )
            }
        m = self.data
        if (
            any(not np.isfinite(v).all() for v in m.values())
            or min(m["scale"]) <= 0
            or min(m["hiddenScale"]) <= 0
            or m["weight"].shape
            != (m["mean"].shape if meta["schema"] == SCHEMA else (5, len(m["mean"])))
            or m["scale"].shape != m["mean"].shape
        ):
            raise ValueError("Invalid longitudinal decision weights")

    def predict(self, names, h, state, p):
        if not eligible(names) or names[int(np.argmax(p))] not in NAMES:
            return p
        m = self.data
        h = np.asarray(h, "f8")
        h = h / max(1e-8, np.linalg.norm(h))
        v = np.clip((h - m["hiddenMean"]) @ m["basis"] / m["hiddenScale"], -4, 4)
        f = np.stack(
            [features(n, state, v, p[i]) for i, n in enumerate(names) if n in NAMES]
        )
        z = np.clip((f - m["mean"]) / m["scale"], -4, 4)
        return vote(names, p, z, m["weight"], m["strength"][0])
