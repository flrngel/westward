"""Estimate whether an adjacent lane will still offer more room after a merge."""

from bisect import bisect_left
import json
import math
from pathlib import Path

from drivers.local_vision.range_quality import probability

MODEL = None
MOTOR = ("bus", "truck", "car")


def corridor(lane):
    """Use a local straight continuation only when the observed lane supports it."""
    if not lane or lane[0][1] > 1.5:
        return None
    points = []
    for p in lane:
        if points and (
            p[1] <= points[-1][1]
            or abs(p[0] - points[-1][0]) > 0.23 * (p[1] - points[-1][1])
        ):
            break
        points.append(p)
    if len(points) < 4 or points[-1][1] < 24:
        return None
    return tuple(p[1] for p in points), tuple(p[0] for p in points)


def axis(geometry, z):
    zs, xs = geometry
    i = max(1, min(len(zs) - 1, bisect_left(zs, z)))
    return xs[i - 1] + (xs[i] - xs[i - 1]) * (z - zs[i - 1]) / (zs[i] - zs[i - 1])


def features(actors, geom, shift, speed, gap, closing, yaw_rate, bands):
    if not geom or not 1.6 < speed < 16 or abs(yaw_rate) > 6 or abs(shift) < 2.6:
        return None
    # Order by the near face. Capture the second vehicle and the rear gap
    # as well as the lead because an apparently empty slot can be closing.
    lanes = [[], []]
    rear = [55.0, 0.0]
    for a in actors:
        shape = a["footprint"]
        x, z = shape["center"]
        if a["ageS"] > 0.42 or z < -30 or z > 66:
            continue
        lane_x = axis(geom, z)
        cross = abs(math.sin(math.radians(shape.get("axisDeg") or 0)))
        half = 0.5 * (shape["widthM"] + cross * shape["lengthM"])
        for j, offset in enumerate((0.0, shift)):
            error = abs(x - lane_x - offset)
            if error > 0.85 + half:
                continue
            v = a["forecast"][0][1] - a["at"][1] if a["forecast"] else 0.0
            if z > 1.0:
                lanes[j].append(
                    (
                        max(0.0, z - 2.33 - 0.5 * shape["lengthM"]),
                        max(-25.0, min(30.0, v)),
                        error,
                        cross,
                        a["confidence"],
                        int(a["kind"] in MOTOR),
                        a["ageS"],
                    )
                )
            elif j and -z < rear[0]:
                rear = [-z, v]
    for lane in lanes:
        lane.sort()
    if not lanes[0] or lanes[0][0][0] > 50 or lanes[0][0][5] != 1:
        return None
    x = [
        speed,
        shift,
        gap if gap is not None else 75.0,
        closing or 0.0,
        abs(yaw_rate),
        *rear,
    ]
    for lane in lanes:
        x.append(len(lane))
        for i in (0, 1):
            x.extend(
                lane[i] if len(lane) > i else (68.0, 20.0, 3.0, 0.0, 0.0, 0.0, 2.0)
            )
    x.extend(b.get("livePavementFraction", 0.0) for b in bands[:3])
    return x if len(x) == 40 else None


def threshold(model, x):
    # Spacing across three seconds is a utility estimate. Only let the
    # visible extra room corroborate it when a confident present lead
    # lies inside the local camera corridor.
    if x[23] - x[8] > 20 and x[12] > .55 and x[8] < 36:
        return .80
    return model["threshold"]


def advantage(x):
    global MODEL
    if x is None:
        return False
    if MODEL is None:
        MODEL = json.loads(Path(__file__).with_suffix(".json").read_text())
    return probability(MODEL, x) >= threshold(MODEL, x)
