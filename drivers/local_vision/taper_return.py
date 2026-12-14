"""Check whether a necessary walking-speed lane return can finish before a visible stop line."""

import math


def before_line(speed, offset, line, intersection, light):
    if not (
        0 <= speed <= 1.25
        and line is not None
        and light["aspect"] == light["observed"] == "green"
        and light["associated"]
        and light["source"] == "visible housing"
        and not light["committed"]
    ):
        return False
    # The cubic lane-change trajectory completes after this length. Include the
    # front of the actual car plus a metre between the finished shift and the line.
    reach = max(7 + speed, 4 * abs(offset), speed * math.sqrt(2 * abs(offset)))
    bound = line if intersection is None else min(line, intersection["distanceM"])
    return reach + 2.33 + 1.0 < bound


def stopped_behind(actor):
    b = actor["footprint"]
    if (
        actor["kind"] not in ("car", "truck", "bus")
        or actor["ageS"] > 0.03
        or actor["stationaryObservedS"] < 1.2
        or b.get("cameraCount", 0) < 2
        or b.get("boxIoU", 0) < 0.72
        or b.get("axisDeg") is None
        or not actor["forecast"]
        or not any(
            k in actor["views"]
            for k in (
                "rear",
                "rear-right",
                "rear-left",
                "left-repeater",
                "right-repeater",
            )
        )
    ):
        return False
    angle = math.radians(b["axisDeg"])
    if abs(math.sin(angle)) > 0.58:
        return False
    extent = 0.5 * (
        abs(math.cos(angle)) * b["lengthM"] + abs(math.sin(angle)) * b["widthM"]
    )
    dx, dz = actor["at"]
    if any(math.hypot(x - dx, z - dz) > 0.36 for x, z in actor["forecast"]):
        return False
    # Check the entire forwardmost silhouette and its most forward displacement.
    # A stopped rear car gets a 2.7 m gap plus a further metre for pose error.
    nose = b["center"][1] + extent + max(0, max(z - dz for _, z in actor["forecast"]))
    return nose < -2.33 - 2.7 - 1.0
