"""Forecast short-horizon wheel travel from camera reconstruction and the current bus."""

import numpy as np

from .local_motion_residual import LocalMotionResidual


def xstate(s):
    v = s["vehicle"]
    r = s["road"]
    t = s["temporal"]
    ps = s["feasiblePaths"]
    a = s.get("nearbyRoadUsers", [])
    speed = max(0, v["wheelSpeedMps"])
    gap = t.get("frontGapM")
    close = t.get("closingMps")
    stop = r.get("plannedStopLineAheadM")
    turn = s["navigation"].get("nextTurn")
    ts = [p["targetMph"] * 0.44704 for p in ps.values()]
    zs = [p["inThreeSecondsM"][1] for p in ps.values()]
    hist = t.get("recent") or []
    f = [
        speed,
        v.get("longitudinalAccelMps2", 0),
        v.get("pitchDeg", 0),
        v.get("rackDeg", 0),
        abs(v.get("yawRateDegS", 0)),
        v.get("throttle", 0),
        v.get("brake", 0),
        float(gap is not None),
        min(85, gap if gap is not None else 85),
        close or 0,
        min(20, t.get("timeToContactS") or 20),
        min(85, (stop if stop is not None else 85)),
        min(
            100,
            (r.get("stopLineAheadM") if r.get("stopLineAheadM") is not None else 100),
        ),
        float(r["visibleCrosswalk"]),
        float(bool(r["constraint"])),
        float(bool(r["occludedSides"])),
        float(r.get("clearingIntersection", False)),
        *(
            float(r["signalForOurApproach"] == k)
            for k in ("red", "amber", "green", "unknown")
        ),
        min(200, turn["distanceM"] if turn else 200),
        s["navigation"]["limitMph"] * 0.44704,
        max(ts) - speed,
        max(zs) - 3 * speed,
        min(zs) - 3 * speed,
        len(ps),
    ]
    f += [
        *(
            (x in ps)
            for x in (
                "follow",
                "proceed",
                "approach_stop",
                "creep",
                "slow_for_traffic",
                "approach_junction",
            )
        ),
        min(4, t.get("intentAgeS") or 0),
        int(t.get("previousManeuver") == "yield"),
    ]
    old = next((e for e in hist if 0.4 <= e.get("secondsAgo", 0) <= 2.2), {})
    f += [
        (speed - old["speedMph"] * 0.44704) / old["secondsAgo"]
        if "speedMph" in old
        else 0,
        (gap - old["gapM"]) / old["secondsAgo"]
        if old.get("gapM") is not None and gap is not None
        else 0,
        sum(1 for e in hist if e.get("nearConflict")),
    ]
    for filt in [
        lambda obj: obj["relation"] == "ahead in lane",
        lambda obj: (
            obj["kind"]
            in ("pedestrian", "bicycle", "rider (bicycle or motorcycle)", "motorcycle")
        ),
    ]:
        arr = sorted(
            (obj for obj in a if filt(obj) and -2 <= obj["rightForwardM"][1] < 70),
            key=lambda obj: obj["rightForwardM"][1],
        )
        b = arr[0] if arr else {}
        e = b.get("evidence") or {}
        center = b.get("bodyCenterM") or b.get("rightForwardM") or [8, 75]
        f += [
            len(arr),
            abs(center[0]),
            center[1],
            e.get("observationAgeS") or 0,
            (e.get("motionMps") or [0, 0])[1],
            e.get("geometryWeight") or 0,
            bool(b.get("conflictsWith")),
        ]
    for band in [*(r.get("forwardStripSurface") or []), {}, {}, {}][:3]:
        f.extend([band.get("occludedFraction") or 0, band.get("evidenceWeight") or 0])
    return np.nan_to_num(np.array(f, dtype="f8"))


class WheelForecast:
    keys = ("wheel.children", "wheel.feature", "wheel.cut", "wheel.value")

    optional = LocalMotionResidual.keys

    def __init__(self, tensors):
        self.local = (
            LocalMotionResidual(tensors)
            if any(k in tensors for k in self.optional)
            else None
        )
        self.children, self.features, self.cuts, self.values = (
            tensors[k] for k in self.keys
        )
        shape = self.features.shape
        if (
            len(shape) != 2
            or not 1 <= shape[0] <= 128
            or not 1 <= shape[1] <= 2048
            or self.children.shape != (*shape, 2)
            or self.cuts.shape != shape
            or self.values.shape != (*shape, 2)
            or not np.all(np.isfinite(self.values))
            or not np.all(np.isfinite(self.cuts))
            or (self.children >= shape[1]).any()
        ):
            raise ValueError("Invalid wheel travel forecast")
        self.trees = np.arange(shape[0])

    def travel(self, state):
        x = xstate(state).astype(np.float32)
        nodes = np.zeros_like(self.trees)
        for _ in range(20):
            f = self.features[self.trees, nodes]
            live = f >= 0
            if not np.any(live):
                break
            if np.max(f) >= len(x):
                raise ValueError("Wheel input dimension changed")
            branch = (x[np.maximum(0, f)] > self.cuts[self.trees, nodes]).astype(int)
            next_nodes = self.children[self.trees, nodes, branch]
            if np.any(next_nodes[live] < 0):
                raise ValueError("Invalid tree child")
            nodes = np.where(live, next_nodes, nodes)
        else:
            raise ValueError("Wheel forecast tree exceeds its supported depth")
        v = max(0, state["vehicle"]["wheelSpeedMps"])
        base = np.maximum(
            0, np.asarray([v, 3 * v]) + self.values[self.trees, nodes].mean(0)
        )
        return self.local.adjust(state, base) if self.local else base


def relative_travel(estimate, name, state):
    """Compare a checked trajectory with expected one- and three-second progress."""
    from .trajectory_planner import SERVICE_DECEL, pedal_acceleration

    p = state["feasiblePaths"][name]
    v = max(0.0, state["vehicle"]["wheelSpeedMps"])
    a = (
        -SERVICE_DECEL
        if name == "yield"
        else pedal_acceleration(v, p["targetMph"] * 0.44704)
    )
    t = min(1.0, v / (-a)) if a < -0.001 else 1.0
    z3 = max(0.0, p["inThreeSecondsM"][1])
    z1 = min(z3, max(0.0, v * t + 0.5 * a * t * t))
    e1, e3 = np.asarray([z1, z3]) - estimate
    return np.array(
        [
            abs(e1),
            abs(e3) / 3,
            max(e1, 0),
            max(e3, 0) / 3,
            max(-e1, 0),
            max(-e3, 0) / 3,
            abs(e1) / (1 + v),
            abs(e3) / (1 + 3 * v),
            (name == "yield") * (estimate[0] - v),
            (name == "yield") * (estimate[1] / 3 - v),
            (z1 - v) * (estimate[0] - v),
            (z3 / 3 - v) * (estimate[1] / 3 - v),
        ]
    )
