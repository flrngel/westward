"""Compare longitudinal alternatives using the native D1 answer slot and their proposed motion."""

import hashlib
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .short_preference import physical
from .wheel_forecast import WheelForecast, relative_travel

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


def control_features(name, state, visual, prior):
    """Represent how each offered speed would change the car's recent observed motion."""
    from .trajectory_planner import SERVICE_DECEL, pedal_acceleration

    v, t = state["vehicle"], state["temporal"]
    speed = max(0.0, v["wheelSpeedMps"])
    target = state["feasiblePaths"][name]["targetMph"] * 0.44704
    # Nominal demand only. The downstream servo still applies all signal and headway bounds.
    demand = -SERVICE_DECEL if name == "yield" else pedal_acceleration(speed, target)
    accel = np.clip(v.get("longitudinalAccelMps2", 0), -9, 5)
    drag = 0.92 + 0.0024 * speed**2 - 9.81 * np.sin(np.deg2rad(v.get("pitchDeg", 0)))
    current = v.get("throttle", 0) * (
        0.92 + 4.8 * max(0.18, 1 - speed / 54)
    ) - 8.5 * v.get("brake", 0)
    effort = demand + drag
    previous = t.get("previousManeuver")
    history = [e for e in t.get("recent", []) if 0.4 <= e.get("secondsAgo", 0) <= 2]
    past = max(history, key=lambda e: e["secondsAgo"], default={})
    dt = past.get("secondsAgo", 1)
    trend = np.clip(
        (speed - past.get("speedMph", speed / 0.44704) * 0.44704) / dt, -9, 5
    )
    gap = t.get("frontGapM")
    change = (
        np.clip((gap - past["gapM"]) / dt, -12, 12)
        if gap is not None and past.get("gapM") is not None
        else 0
    )
    accelerating, braking = max(demand, 0), max(-demand, 0)
    moving = min(1.0, speed / 2.0)
    return np.r_[
        features(name, state, visual, prior),
        abs(demand - accel),
        abs(effort - current),
        max(0, current - effort),
        max(0, effort - current),
        abs(demand - trend),
        demand * trend,
        demand * accel,
        accelerating * change,
        braking * change,
        accelerating * v.get("brake", 0),
        braking * v.get("throttle", 0),
        accelerating * (1 - moving),
        braking * (1 - moving),
        (name == previous) * min(t.get("intentAgeS") or 0, 6),
        (name == previous) * abs(demand - accel),
        accelerating * float(previous == "yield"),
        braking * float(previous == "yield"),
        accelerating * drag,
        braking * drag,
    ]


def traffic_pacing(state):
    """The traffic pace head does not train the reference pedestrian-crossing behavior."""
    if state["road"]["visibleCrosswalk"]:
        return False
    for actor in state.get("nearbyRoadUsers", ()):
        if actor["kind"] in (
            "pedestrian",
            "bicycle",
            "motorcycle",
            "rider (bicycle or motorcycle)",
        ) and (
            actor.get("conflictsWith")
            or actor["relation"] in ("in crosswalk", "crossing path")
        ):
            return False
    return True


def through_traffic(state):
    """Longitudinal teacher targets have no authority over a planned or active lane transfer."""
    return (
        traffic_pacing(state)
        and state["vehicle"]["gear"] == "D"
        and not state["road"].get("merging")
        and not any(
            n in state["feasiblePaths"]
            for n in ("change_left", "change_right", "abort_change")
        )
        and state["temporal"].get("previousManeuver")
        not in ("change_left", "change_right", "abort_change")
    )


def reference_wait(names, prior, state):
    """A dedicated D1 head for offered alternatives to the reference model's wait."""
    if names[int(np.argmax(prior))] != "yield" or not traffic_pacing(state):
        return False
    r = state["road"]
    return (
        state["vehicle"]["gear"] == "D"
        and not r.get("merging")
        and r.get("plannedStopLineAheadM") is None
        and r["signalForOurApproach"] not in ("red", "amber")
        and any(n in NAMES and n != "yield" for n in names)
    )


def observed_green_queue(state):
    """A release model for a slow queue at a freshly observed governing green indication."""
    if not through_traffic(state):
        return False
    road, v = state["road"], state["vehicle"]
    age, gap = road.get("signalObservationAgeS"), state["temporal"].get("frontGapM")
    return bool(
        road.get("signalForOurApproach") == road.get("observedAspect") == "green"
        and age is not None
        and 0 <= age <= 0.25
        and any(
            h.get("aspect") == "green" and h.get("views")
            for h in road.get("governingHeads", [])
        )
        and not road.get("visibleCrosswalk")
        and gap is not None
        and 0 < gap <= 30
        and 0 <= v["wheelSpeedMps"] <= 5
    )


def green_queue_wait(names, prior, state):
    return observed_green_queue(state) and reference_wait(names, prior, state)


def reference_slow(names, prior, state):
    """Fit an optional residual for incumbent waits and slow following decisions only."""
    if reference_wait(names, prior, state):
        return True
    chosen = names[int(np.argmax(prior))]
    r = state["road"]
    if chosen not in ("creep", "slow_for_traffic", "follow") or not traffic_pacing(
        state
    ):
        return False
    if (
        state["vehicle"]["gear"] != "D"
        or r.get("merging")
        or r.get("plannedStopLineAheadM") is not None
        or r["signalForOurApproach"] in ("red", "amber")
    ):
        return False
    # A vehicle length of projected progress distinguishes two offered movements.
    # No speed is assigned here. Native D1 can still select genuine braking.
    opts = state["feasiblePaths"]
    current = opts[chosen]["inThreeSecondsM"][1]
    return any(
        n in NAMES and n != "yield" and opts[n]["inThreeSecondsM"][1] - current >= 4.66
        for n in names
    )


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


FORECAST_SCHEMA = "westward-d1-wheel-trajectory-consensus-v1"


def trajectory_features(estimate):
    return lambda n, s, v, p: np.r_[
        control_features(n, s, v, p), relative_travel(estimate, n, s)
    ]


CONTROL_SCHEMA = "westward-d1-control-history-consensus-v1"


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
                meta["schema"]
                not in (SCHEMA, CONSENSUS_SCHEMA, CONTROL_SCHEMA, FORECAST_SCHEMA)
                or meta["parent"]
                != hashlib.sha256(
                    (directory / "maneuver-head.safetensors").read_bytes()
                ).hexdigest()
            ):
                raise ValueError(
                    "The choice model and its reference weights do not match"
                )
            self.green_queue_only = meta.get("scope") == "observed green queue"
            self.through_only = meta.get("scope", "all") == "through traffic"
            self.slow_only = meta.get("scope", "all") == "reference slow"
            self.wait_only = meta.get("scope", "all") == "reference wait"
            self.traffic_only = meta.get("scope", "all") in (
                "traffic pacing",
                "reference wait",
                "reference slow",
                "through traffic",
                "observed green queue",
            )
            if meta.get("scope", "all") not in (
                "all",
                "traffic pacing",
                "reference wait",
                "reference slow",
                "through traffic",
                "observed green queue",
            ):
                raise ValueError("Unknown pace adaptation scope")
            self.forecast = (
                WheelForecast(
                    {
                        k: f.get_tensor(k)
                        for k in (*WheelForecast.keys, *WheelForecast.optional)
                        if k in f.keys()
                    }
                )
                if meta["schema"] == FORECAST_SCHEMA
                else None
            )
            self.features = (
                control_features if meta["schema"] == CONTROL_SCHEMA else features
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
        if (
            (self.traffic_only and not traffic_pacing(state))
            or (self.through_only and not through_traffic(state))
            or (self.wait_only and not reference_wait(names, p, state))
            or (self.green_queue_only and not green_queue_wait(names, p, state))
            or (self.slow_only and not reference_slow(names, p, state))
            or not eligible(names)
            or names[int(np.argmax(p))] not in NAMES
        ):
            return p
        m = self.data
        h = np.asarray(h, "f8")
        h = h / max(1e-8, np.linalg.norm(h))
        v = np.clip((h - m["hiddenMean"]) @ m["basis"] / m["hiddenScale"], -4, 4)
        encode = (
            trajectory_features(self.forecast.travel(state))
            if self.forecast
            else self.features
        )
        f = np.stack(
            [encode(n, state, v, p[i]) for i, n in enumerate(names) if n in NAMES]
        )
        z = np.clip((f - m["mean"]) / m["scale"], -4, 4)
        return vote(names, p, z, m["weight"], m["strength"][0])
