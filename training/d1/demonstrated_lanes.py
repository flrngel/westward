"""Sample queue releases and passes from the offline driver's measured motions."""

import hashlib
import json
from itertools import groupby

import numpy as np

from drivers.local_vision.lane_decisions import actions
from drivers.local_vision.road_scene import path_axes


def spans(flags, minimum):
    for active, it in groupby(enumerate(flags), key=lambda q: bool(q[1])):
        group = list(it)
        if active and len(group) >= minimum:
            yield group[0][0], group[-1][0] + 1


def coverage(tape, n, focused=False):
    # These windows select exposures for offline labeling. The event that
    # selected a window is never included in the policy observation.
    states = []
    with tape.open() as f:
        for i, l in enumerate(f):
            if i >= n:
                break
            q = json.loads(l)
            b = q["bus"][-1]
            states.append(
                (
                    b["wheelSpeedMps"],
                    b["yawRateDegS"],
                    q["command"].get("indicator", "off"),
                )
            )
    if len(states) != n:
        raise ValueError("Missing onboard source for event windows")
    mask = bytearray(int(i % 450 < 125) for i in range(n))
    tags = []
    for direction in ("left", "right"):
        tags.extend(
            (a, b, direction) for a, b in spans([z[2] == direction for z in states], 3)
        )
    tags.extend(
        (a, b, "turn")
        for a, b in spans([v >= 1.5 and abs(w) >= 9 for v, w, _ in states], 3)
    )
    tags.extend(
        (b, b, "restart") for a, b in spans([v < 0.25 for v, *_ in states], 10) if b < n
    )
    if focused:
        # Cover all parts of the trip with a fixed number of separate windows.
        # Capping each event type keeps long stationary queues from consuming
        # the full camera budget. Keep eight seconds after a signaled pass.
        def spread(items, limit):
            if not items:
                return []
            indices = (
                np.linspace(0, len(items) - 1, min(len(items), limit))
                .round()
                .astype(int)
            )
            return [items[i] for i in indices]

        selected = []
        for key, limit in [("left", 3), ("right", 3), ("restart", 3), ("turn", 3)]:
            selected.extend(spread([v for v in tags if v[2] == key], limit))
        cruises = [
            (a, a + 2, "cruise")
            for a, b in spans(
                [v > 5 and abs(w) < 2 and i == "off" for v, w, i in states], 75
            )
        ]
        selected.extend(spread(cruises, 3))
        tags = sorted(selected)
        mask = bytearray(n)
        for a, b, _ in tags:
            begin, end = max(0, a - 48), min(n, min(b, a + 28) + 48)
            mask[begin:end] = bytes([1]) * (end - begin)
    for a, b, _ in [] if focused else tags:
        begin, end = max(0, a - 30), min(n, b + 25)
        mask[begin:end] = bytes([1]) * (end - begin)
    return mask, {
        "events": tags,
        "tickMaskSHA256": hashlib.sha256(mask).hexdigest(),
        "photos": sum(mask),
    }


def label(row, arc, indicators):
    if arc is None:
        return
    st = row["modelInput"]
    through, shifts = actions(list(st["feasiblePaths"]), st)
    if not through or not shifts:
        return
    lane = row["roadScene"]["lane"]
    limits = next(
        (
            v
            for v in row["roadScene"]["map"]["laneOptions"]
            if v["range"][0] <= 1 < v["range"][1]
        ),
        None,
    )
    if not limits or len(lane) < 2 or abs(path_axes(lane, 0)[0]) > 0.75:
        return
    # Use the forward, measured extent of this lane. Interpolation beyond
    # its last visible waypoint must never be evidence for completing a pass.
    end = lane[0][1]
    for p in lane[1:]:
        if p[1] <= end:
            break
        end = p[1]
    if not 5 < arc[-1][1] <= min(end, limits["range"][1]) or len(indicators) != len(
        arc
    ):
        return
    side = np.array([x - path_axes(lane, z)[0] for x, z, _ in arc])
    pitch = limits["pitch"]
    if pitch <= 0 or abs(side[0]) > 0.85:
        return
    sign = {"left": -1, "right": 1}
    if all(v == "off" for v in indicators) and np.max(np.abs(side)) < 0.85:
        return {"choice": "keep", "offsetsM": side.round(3).tolist()}
    for direction, val in sign.items():
        name = "change_" + direction
        if (
            name not in shifts
            or indicators.count(direction) < 3
            or any(s not in ("off", direction) for s in indicators)
        ):
            continue
        # Three final exposures on the receiving side plus sustained movement
        # across the original centre. A signal alone does not label a pass.
        moved = val * side
        if (
            np.min(moved[-3:]) > 0.57 * pitch
            and abs(moved[-1] - pitch) < 0.42 * pitch
            and min(moved) > -0.65
        ):
            return {"choice": name, "offsetsM": side.round(3).tolist()}


class LaneHistory:
    """Label a pre-decision observation only after seeing its subsequent lane occupancy."""

    def __init__(self):
        from collections import deque

        self.trace = deque(maxlen=41)
        self.pending = {}
        self.last_saved = -100

    def clear(self):
        self.trace.clear()
        self.pending.clear()

    def advance(self, k, side, street, make, save):
        if self.trace and self.trace[-1][0] + 1 != k:
            self.clear()
        self.trace.append((k, side, street))
        if (
            k % 5 == 0
            and len(self.trace) >= 3
            and all(v[1] == 0 for v in list(self.trace)[-3:])
        ):
            point = make()
            if point is not None:
                self.pending[k] = point
        point = self.pending.pop(k - 40, None)
        if point is None or len(self.trace) != 41:
            return
        values = [v[1] for v in self.trace]
        if len({s for _, _, s in self.trace}) != 1:
            return
        outcome = None
        if (
            values.count(0) >= 38
            and not any(v in (-1, 1) for v in values)
            and all(v == 0 for v in values[-4:])
        ):
            outcome = 0
        for d in (-1, 1):
            if (
                -d not in values
                and all(v == d for v in values[-4:])
                and d in values[1:30]
                and values.count(d) >= 5
            ):
                outcome = d
        if outcome is None or outcome and outcome not in point["sides"]:
            return
        if k - self.last_saved < (5 if outcome else 15):
            return
        self.last_saved = k
        save(point, outcome, values)
