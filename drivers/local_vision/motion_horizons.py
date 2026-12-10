"""Predict the instructor's short motion and subsequent pace from the native D1 answer slot."""

import numpy as np
from safetensors.numpy import load_file
from .wheel_forecast import xstate

FILE = "motion-horizons.safetensors"
CHOICES = {
    "yield",
    "creep",
    "follow",
    "slow_for_traffic",
    "proceed",
    "approach_stop",
    "approach_crosswalk",
    "approach_junction",
}
SCALE = np.array([2.0, 3.0, 1.5, 7.0, 5.0, 7.0])


def eligible(ns):
    return len(set(ns) & CHOICES) >= 2 and not any(
        k in ns
        for k in (
            "back_off",
            "clear_rear",
            "abort_change",
            "change_left",
            "change_right",
            "track_lane",
        )
    )


def context(n, h, s, p, m):
    u = np.asarray(h, "f8")
    u = u / max(1e-8, np.linalg.norm(u))
    projection = np.clip((u - m["center"]) @ m["basis"] / m["spread"], -4, 4)
    return np.r_[
        xstate(s),
        projection,
        *[p[n.index(k)] if k in n else -1.0 for k in sorted(CHOICES)],
    ]


def costs(s, n, y):
    v = max(0.0, s["vehicle"]["wheelSpeedMps"])
    speed1 = y[:, 1]
    d1 = y[:, 2]
    d3 = y[:, 3]
    result = []
    for name in n:
        q = s["feasiblePaths"][name]
        goal = q["targetMph"] * 0.44704
        a = np.clip((goal - v) * 1.6, -3.2, 3.55)
        v1 = max(0.0, v + a)
        first = 0.5 * (v + v1)
        result.append(
            abs(d3 - q["inThreeSecondsM"][1])
            + 0.58 * abs(speed1 - v1)
            + 0.45 * abs(d1 - first)
        )
    return np.stack(result, axis=-1)


class MotionHorizons:
    def __init__(self, path=None, model=None):
        self.a = load_file(str(path / FILE)) if model is None else model
        a = self.a
        self.ids = np.arange(a["feature"].shape[0])
        if (
            a["values"].shape != (*a["feature"].shape, 6)
            or a["children"].shape != (*a["feature"].shape, 2)
            or a["basis"].shape != (len(a["center"]), len(a["spread"]))
            or not all(np.isfinite(z).all() for z in a.values())
        ):
            raise ValueError("Invalid motion horizon head")

    def forecasts(self, n, h, s, p):
        a = self.a
        x = np.asarray(context(n, h, s, p, a), "f4")
        ids = self.ids
        node = np.zeros(len(ids), int)
        for _ in range(32):
            ft = a["feature"][ids, node]
            live = ft >= 0
            if not live.any():
                vals = a["values"][ids, node].reshape(4, -1, 6).mean(axis=1)
                v = max(0.0, s["vehicle"]["wheelSpeedMps"])
                return np.maximum(0.0, vals * SCALE + v * np.array([1, 1, 1, 3, 1, 1]))
            nxt = a["children"][
                ids, node, (x[np.maximum(ft, 0)] > a["cuts"][ids, node]).astype(int)
            ]
            node = np.where(live, nxt, node)
        raise ValueError("Invalid horizon tree depth")

    def decide(self, n, s, p, y):
        old = n[int(np.argmax(p))]
        if not eligible(n) or old not in CHOICES:
            return p
        c = costs(s, n, y)
        o = n.index(old)
        m = self.a
        threshold, quorum = m["criteria"]
        best = o
        score = threshold
        for j, new in enumerate(n):
            if j == o or new not in CHOICES:
                continue
            delta = c[:, o] - c[:, j]
            if delta.mean() <= score or min(delta) < quorum:
                continue
            paths = s["feasiblePaths"]
            v = s["vehicle"]["wheelSpeedMps"]
            rd = s["road"]
            tm = s["temporal"]
            faster = (
                paths[new]["inThreeSecondsM"][1]
                > paths[old]["inThreeSecondsM"][1] + 0.2
            )
            if faster:
                if rd.get("occludedSides") or (
                    tm.get("timeToContactS") is not None
                    and 0 <= tm["timeToContactS"] < 2.5
                ):
                    continue
                if any(
                    a["kind"] in ("pedestrian", "bicycle", "motorcycle")
                    and (
                        a["relation"] in ("in crosswalk", "crossing path")
                        or new in a.get("conflictsWith", [])
                    )
                    for a in s["nearbyRoadUsers"]
                ):
                    continue
                if (
                    rd["signalForOurApproach"] in ("red", "amber")
                    and new != "approach_stop"
                ):
                    continue
                if v < 1.3 and (
                    min(y[:, 0]) <= max(0.35, v + 0.12) or min(y[:, 4]) < 0.8
                ):
                    continue
            elif new == "yield" and min(y[:, 0]) > v + 0.25 and min(y[:, 4]) > 2:
                continue
            best = j
            score = delta.mean()
        if best == o:
            return p
        q = np.asarray(p, "f8").copy()
        q[best], q[o] = q[o], q[best]
        return q

    def predict(self, n, h, s, p):
        if not eligible(n):
            return p
        return self.decide(n, s, p, self.forecasts(n, h, s, p))
