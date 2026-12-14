"""Braking reserve for a fast pass that turns across the car's nose."""

import math

from .oncoming import reference


def intercept(track, lane, speed):
    shape = track.get("body")
    gain = track.get("relativeForwardMps") or 0
    if (
        speed <= 4
        or gain <= 2.5
        or track["kind"] not in ("car", "truck", "bus")
        or track["ageS"] > 0.05
        or track.get("cycleAmbiguous")
        or not shape
        or shape.get("axisDeg") is None
        or (shape.get("boxIoU") or 0) < 0.7
        or not any(v.startswith("front-") for v in track["views"])
        or not any("pillar" in v or "repeater" in v for v in track["views"])
    ):
        return
    x, z = shape["center"]
    length = shape["lengthM"]
    if not (2 < abs(x) < 10 and -length < z < 2.33 + length):
        return
    pose = reference(lane, z)
    if pose is None:
        return
    center, slope = pose
    side = math.copysign(1, x)
    # The camera box has no distinguishable front and back. Choose the
    # forward half-turn because this is a track gaining on us from behind.
    yaw = math.radians(shape["axisDeg"]) - math.atan(slope)
    angle = side * ((yaw + math.pi / 2) % math.pi - math.pi / 2)
    forward = speed + gain
    drift = side * ((track.get("relativeRightMps") or 0) - forward * slope)
    # Both measured transverse motion and the fitted silhouette must
    # point into the corridor at more than half a lane per second.
    closing = min(-drift, -forward * math.sin(angle))
    if closing < 2:
        return
    extent = (length * abs(math.sin(angle)) + shape["widthM"] * math.cos(angle)) * 0.5
    clearance = side * (x - center) / math.hypot(1, slope) - extent - 1.2
    time = max(0.2, clearance / closing)
    if time > min(1.4, speed / 8.5 + 0.2) or z + gain * time < 0:
        return
    return {
        "actor": track["id"],
        "timeS": round(time, 3),
        "closingMps": round(closing, 3),
        "decelMps2": min(8.5, speed / (2 * time)),
    }


def reserve(tracks, lane, speed):
    risks = (intercept(t, lane, speed) for t in tracks)
    return max(filter(None, risks), default=None, key=lambda x: x["decelMps2"])
