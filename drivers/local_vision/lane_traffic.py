"""Describe the visible queues on either side of a proposed lane change."""

import math

from .road_scene import path_axes


def lane_evidence(actors, lane, shift, pitch):
    found = []
    for actor in actors:
        if (
            actor["kind"] not in ("car", "truck", "bus")
            or actor["ageS"] > 0.42
            or actor.get("cycleAmbiguous")
        ):
            continue
        body = actor["footprint"]
        x, z = body["center"]
        if not 3 < z < 68:
            continue
        center = path_axes(lane, z)[0] + shift
        if abs(x - center) > min(1.48, pitch * 0.43):
            continue
        angle = body.get("axisDeg")
        if angle is None or abs(math.sin(math.radians(angle))) > 0.50:
            continue
        rad = math.radians(angle)
        length = (
            abs(math.cos(rad)) * body["lengthM"] + abs(math.sin(rad)) * body["widthM"]
        )
        forward = (
            actor["forecast"][0][1] - actor["at"][1] if actor["forecast"] else None
        )
        found.append((max(0.0, z - length / 2 - 2.33), forward))
    found.sort(key=lambda a: a[0])
    return {
        "observedVehicles": len(found),
        "nearestClearanceM": round(found[0][0], 1) if found else None,
        "nearestPaceMps": round(found[0][1], 1)
        if found and found[0][1] is not None
        else None,
    }


def observed_choices(lane, options, actors, speed, pitch):
    from .lane_change import lane_offset

    own = lane_evidence(actors, lane, 0, pitch)
    pairs = {}
    for side in (-1, 1):
        offset = lane_offset(options, side, max(30.0, 3 * speed))
        if offset is None:
            continue
        adjacent = lane_evidence(actors, lane, offset, pitch)
        if own["observedVehicles"] or adjacent["observedVehicles"]:
            pairs[side] = {
                "current": own,
                "adjacent": adjacent,
                "side": "left" if side < 0 else "right",
            }
    return pairs
