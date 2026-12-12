"""Preserve a view of a confirmed light when an upright nears its housing."""

import numpy as np


def mast_side(image, box):
    """Side of a dark, narrow post extending above and below the lamp.

    The housing itself and a short span of wire should not qualify. A post
    with an uncertain silhouette or an ambiguous side gives no guidance.
    """
    x, y, w, h = box
    if not 7 <= w <= 27 or y < 16 or y + h > image.shape[0] // 2 or not 1.4 * w <= h <= 2.6 * w:
        return 0
    center = x + w / 2
    left = max(0, x - 2 * w)
    crop = image[: y + h + 32, left : x + 3 * w]
    dark = (crop.max(axis=2) < 78) & (np.ptp(crop, axis=2) < 25)
    columns = dark.mean(axis=0) > 0.87
    transitions = np.diff(columns.astype(np.int8))
    starts = np.flatnonzero(transitions == 1) + 1
    ends = np.flatnonzero(transitions == -1) + 1
    sides = set()
    for a in starts:
        end = ends[ends > a]
        if not end.size:
            continue
        b = end[0]
        delta = left + (a + b) / 2 - center
        if max(2, 0.16 * w) <= b - a <= 1.25 * w and 0.42 * w <= abs(delta) <= 1.4 * w:
            sides.add(1 if delta > 0 else -1)
    return sides.pop() if len(sides) == 1 else 0


def sightline(state, light, bias, clear, now):
    """Require two exposures in the same lane. Keep the aim through temporary masking."""
    line = light.get("mappedLineM")
    if not clear or not bias or line is None or not -3 <= line <= 23 or light.get("committed"):
        return None
    station = light["lineStationM"]
    sign = 1 if bias > 0 else -1
    if state and (station != state["line"] or sign != state["side"]):
        state = None
    if not state or not state["offset"]:
        if light.get("mastSide") != sign or line < 7:
            return None
        if not state or not 0 < now - state["time"] <= 0.3:
            return dict(line=station, side=sign, time=now, offset=0.0)
    # Aim toward the lamp. The closer obstruction then moves away from it
    # faster than the lamp moves. Never steer out toward the shoulder.
    gain = min(0.30, round(abs(state["offset"]) + min(0.075, 0.375 * max(0.0, now - state["time"])), 3))
    return dict(line=station, side=sign, time=now, offset=-sign * gain)


def in_lane(center, left, right, offset):
    return center + max(-max(0.0, center - left - 1.25), min(max(0.0, right - center - 1.25), offset))
