"""Check the ego footprint against a visually supported, legal parallel travel lane."""

from .lane_change import lane_offset
from .road_scene import path_axes

MARKS = frozenset(("paint", "yellow", "registered boundary"))


def occupied_parallel(scene, nav):
    bias = scene.get("laneOffsetFromItineraryM", 0.0)
    if not 2.6 <= abs(bias) <= 4.7 or abs(abs(bias) - nav["crossTrackM"]) > 0.8:
        return False
    side = 1 if bias > 0 else -1
    offset = lane_offset(scene["map"]["laneOptions"], side, 24)
    if offset is None or abs(offset - bias) > 0.2:
        return False
    lane = scene["lane"]
    center, left, right = path_axes(lane, 0)
    if abs(center) > 0.68 or left > -1.08 or right < 1.08:
        return False
    if (
        scene.get("itineraryLaneCenterM") is not None
        and abs(scene["itineraryLaneCenterM"] + bias) > 0.78
    ):
        return False
    # Local navigation can put the route in the next lane. At least two road
    # cross sections must independently show both borders around this body.
    measured = [
        q[1]
        for q in lane
        if 0 <= q[1] <= 14
        and q[4] in MARKS
        and q[5] in MARKS
        and q[2] < q[0] - 1.10
        and q[3] > q[0] + 1.10
        and 2.65 <= q[3] - q[2] <= 4.75
    ]
    return bool(measured and max(measured) - min(measured) >= 2.0)
