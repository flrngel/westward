"""Directional imitation labels when the driver's speed falls outside the offered speeds.

Future wheel and IMU samples are training targets only. Verify that the actual path
stays in the same spatial corridor before comparing its progress at multiple times.
"""

import itertools
import json
import math
from collections import deque

from capture_demonstration_bus import integrate, local_motion

from drivers.local_vision.action_values import NAMES


def source_windows(lines):
    """Attach the actual motion from this exposure to the following three seconds."""
    ring = deque()
    pose = (0.0, 0.0, 0.0, 0.0)
    for k, l in enumerate(lines):
        r = json.loads(l)
        if r["frame"] != 12 * k:
            raise ValueError("Broken source chronology")
        if k:
            pose = integrate(pose, r["bus"])
        ring.append((r, pose))
        if len(ring) == 16:
            a, (x, z, h, _) = ring[0]
            arc = [local_motion(ring[j], x, z, h) for j in range(1, 16)]
            for j, key in ((4, "future1"), (14, "future3")):
                if math.dist(arc[j], a["evaluator"][key]) > 1e-5:
                    raise ValueError(
                        "Motion targets differ from the recorded onboard source"
                    )
            yield a, arc
            ring.popleft()
    for r, _ in ring:
        yield r, None


def closest_distance(pt, preview):
    return min(
        math.hypot(pt[0] - ax - f * dx, pt[1] - az - f * dz)
        for (ax, az), (bx, bz) in itertools.pairwise(preview)
        for dx, dz in [(bx - ax, bz - az)]
        for f in [
            max(
                0.0,
                min(
                    1.0,
                    ((pt[0] - ax) * dx + (pt[1] - az) * dz)
                    / max(1e-9, dx * dx + dz * dz),
                ),
            )
        ]
    )


def teach(row, arc):
    if arc is None:
        return
    st = row["modelInput"]
    menu = list(st["feasiblePaths"])
    # The demonstration must stay inside the camera planner's current lane. It
    # cannot label a lane change, a reverse action or a different traffic light.
    if len(menu) < 2 or any(n not in NAMES for n in menu):
        return
    if any(n.startswith("change_") for n in menu) or st["road"].get("merging"):
        return
    if st["road"]["visibleCrosswalk"] or st["road"]["occludedSides"]:
        return
    turns = st["navigation"]["nextTurn"]
    if turns and turns["distanceM"] < 40:
        return
    choices = [
        p for p in row["roadScene"]["plans"] if p["allowed"] and p["name"] in menu
    ]
    if len(choices) != len(menu):
        raise ValueError("Incomplete training menu")
    candidates = [p for p in choices if p["name"] != "yield" and len(p["path"]) >= 2]
    if not candidates:
        return
    # Check every observed future point, at the distance actually reached.
    # A yawing car in a different lane can match a timed endpoint by accident.
    corridor = min(max(closest_distance(a, p["path"]) for a in arc) for p in candidates)
    if corridor > 0.55:
        return
    actual = [arc[k][1] for k in (4, 9, 14)]
    if min(actual) < -0.05 or any(arc[i + 1][1] < arc[i][1] - 0.03 for i in range(14)):
        return
    if max(actual) < 0.5:
        return
    timed = {p["name"]: [p["timed"][j][2] for j in (3, 7, 11)] for p in choices}
    costs = {
        n: sum(
            w * abs(d - z) for w, d, z in zip((0.55, 0.8, 1.0), actual, p, strict=True)
        )
        for n, p in timed.items()
    }
    best, second = sorted(menu, key=costs.get)[:2]
    if costs[second] - costs[best] < min(4.0, max(1.25, 0.15 * actual[-1])):
        return
    # A censored target means the direction is measured but the desired speed
    # is outside the menu. Never invent progress for a hypothetical choice.
    high = all(
        z >= max(a[j] for a in timed.values()) - 0.18 for j, z in enumerate(actual)
    )
    low = all(
        z <= min(a[j] for a in timed.values()) + 0.18 for j, z in enumerate(actual)
    )
    if not high and not low:
        return
    if best == "yield":
        speed = st["vehicle"]["wheelSpeedMps"]
        if not low or speed < 2 or arc[4][2] > speed - 0.4 or arc[-1][2] > speed - 1.2:
            return
    road = st["road"]
    line = road.get("plannedStopLineAheadM")
    if (
        high
        and line is not None
        and road["signalForOurApproach"] != "green"
        and actual[-1] + 3 > line
    ):
        return
    if all(abs(a - b) < 0.5 for a, b in zip(timed[best], actual)):
        return
    return {
        "label": best,
        "reason": "same-corridor measured progress",
        "weight": min(0.8, (costs[second] - costs[best]) / max(3, actual[-1] * 0.3)),
        "corridorErrorM": round(corridor, 4),
        "direction": "above" if high else "below",
        "distancesM": actual,
        "offeredMeters": timed,
    }
