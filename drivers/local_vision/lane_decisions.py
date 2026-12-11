"""D1's conditional choice of lane inside an already feasible forward maneuver."""

import hashlib
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open

FILE = "lane-decisions.safetensors"
SCHEMA = "westward-native-lane-decisions-v1"
THROUGH = ("proceed", "follow", "slow_for_traffic")
SHIFTS = ("change_left", "change_right")


def actions(names, state):
    paths = state["feasiblePaths"]
    if state["road"].get("merging"):
        return [], []
    through = [n for n in names if n in THROUGH]
    shifts = [n for n in names if n in SHIFTS and paths[n].get("observedTraffic") and not paths[n].get("returnToRouteLane")]
    return through, shifts


def features(name, state, embedding, relative_logit):
    path = state["feasiblePaths"][name]
    pair = path["observedTraffic"]
    bus = state["vehicle"]
    speed = max(0.0, bus["wheelSpeedMps"])
    cap = min(40.0, state["navigation"]["limitMph"]) * 0.44704

    def describe(q):
        gap = q["nearestClearanceM"]
        pace = q["nearestPaceMps"]
        return np.array(
            [
                min(3, q["observedVehicles"]),
                min(70.0, gap) if gap is not None else 70.0,
                min(25.0, max(0.0, pace)) if pace is not None else cap,
                float(pace is not None),
                min(80.0, gap / max(1, speed - (pace or 0)))
                if gap is not None
                else 80.0,
            ]
        )

    current = describe(pair["current"])
    adjacent = describe(pair["adjacent"])
    return np.r_[
        current,
        adjacent,
        adjacent - current,
        speed,
        cap,
        path["targetMph"] * 0.44704,
        abs(path["inThreeSecondsM"][0]),
        path["inThreeSecondsM"][1],
        abs(bus["yawRateDegS"]),
        bus["longitudinalAccelMps2"],
        float(name == "change_left"),
        np.clip(relative_logit, -8, 8),
        embedding,
    ]


def compact(hidden, model):
    h = np.asarray(hidden, "f8")
    u = h / max(1e-8, np.linalg.norm(h))
    return np.clip(((u - model["center"]) @ model["basis"]) / model["spread"], -4, 4)


def vector(n, state, h, prior, names, model):
    through, _ = actions(names, state)
    denom = max(prior[names.index(t)] for t in through)
    logit = math.log(max(1e-8, prior[names.index(n)]) / max(1e-8, denom))
    return features(n, state, compact(h, model), logit)


def risks_and_values(x, model):
    xx = np.clip((x - model["mean"]) / model["scale"], -5, 5)
    logits = np.r_[1.0, xx] @ model["weights"]
    return 1 / (1 + np.exp(-np.clip(logits[0], -30, 30))), float(logits[1])


def predict(names, h, state, prior, model):
    if "passLogits" in model:
        from .supported_pass import predict as supported
        return supported(names,h,state,prior,model)
    if "entryProgress" in model:
        from .entry_progress import predict as entry
        return entry(names,h,state,prior,model)
    if "policyWeights" in model:
        from .route_lane_policy import predict as route_policy
        return route_policy(names, h, state, prior, model)
    if "switchWeights" in model:
        from .lasting_switch import predict as reciprocal

        return reciprocal(names, h, state, prior, model)
    through, shifts = actions(names, state)
    if not through or not shifts:
        return prior
    p = np.asarray(prior, "f8").copy()
    # Preserve the total mass assigned to stop, recovery and other distinct maneuvers.
    # Only the native through/shift group is divided by the conditional lane head.
    indices = [names.index(t) for t in through]
    si = [names.index(t) for t in shifts]
    mass = p[indices].sum() + p[si].sum()
    through_cond = p[indices] / max(1e-10, p[indices].sum())
    odds = []
    risk_limit, value_limit, temperature = model["criteria"]
    for s in shifts:
        risk, val = risks_and_values(vector(s, state, h, p, names, model), model)
        odds.append(
            np.exp(np.clip((val - value_limit) / temperature, -18, 12))
            if risk <= risk_limit
            else 0.0
        )
    total = 1.0 + sum(odds)
    p[indices] = mass * through_cond / total
    p[si] = mass * np.asarray(odds) / total
    return p


class LaneDecisions:
    def __init__(self, path: Path, parent):
        with safe_open(path / FILE, framework="numpy") as f:
            meta = f.metadata()
            if (
                meta.get("schema") not in (SCHEMA, "westward-reciprocal-lane-return-v1", "westward-entry-and-return-v1", "westward-native-entry-progress-v1", "westward-supported-native-pass-v1")
                or meta.get("parent") != hashlib.sha256(parent.read_bytes()).hexdigest()
            ):
                raise ValueError("Incompatible lane choice weights")
            self.model = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        m = self.model
        self.route_returns = meta["schema"] == "westward-entry-and-return-v1"
        if meta["schema"] == "westward-supported-native-pass-v1":
            from .supported_pass import validate
            validate(m)
            return
        if meta["schema"] == "westward-native-entry-progress-v1":
            from .entry_progress import validate
            validate(m)
            return
        if self.route_returns:
            from .route_lane_policy import validate
            validate(m)
            return
        if meta["schema"] == "westward-reciprocal-lane-return-v1":
            from .lasting_switch import validate

            validate(m)
            return
        if (
            m["weights"].shape != (len(m["mean"]) + 1, 2)
            or m["scale"].shape != m["mean"].shape
            or m["basis"].shape != (len(m["center"]), len(m["spread"]))
            or m["criteria"].shape != (3,)
            or any(not np.isfinite(v).all() for v in m.values())
            or min(m["scale"]) <= 0
            or min(m["spread"]) <= 0
        ):
            raise ValueError("Malformed lane choice weights")

    def predict(self, names, h, state, prior):
        return predict(names, h, state, prior, self.model)
