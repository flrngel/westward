"""Onboard-only braking reserve for a vehicle approaching on a one-way slip road."""

import math


def inbound_reserve(junction, actors, speed):
    """Consider an alternate path along an inbound slip road with ambiguous visual heading."""
    if (
        not junction
        or speed < 4
        or not 3.0 < junction["distanceM"] < min(35.0, 3.5 + 0.4 * speed + speed**2 / 6.4)
    ):
        return
    # Nav supplies only the direction of the feeder. No agent route, position
    # or right-of-way is taken from the simulator. A parallel lane and a
    # perpendicular side street have different conflict geometry.
    for arm in junction["arms"]:
        if not arm["inLanes"] or arm["outLanes"]:
            continue
        x, z = arm["start"]
        dx, dz = arm["end"][0] - x, arm["end"][1] - z
        length = math.hypot(dx, dz)
        if length < 5 or dz < 0.45 * length or abs(dx) < 0.45 * length:
            continue
        side, forward = dx / length, dz / length
        for a in actors:
            if a["kind"] not in ("car", "truck", "bus") or a["ageS"] > 0.21 or not a["forecast"]:
                continue
            h = a["footprint"]
            if not h or (h.get("boxIoU") or 0) < 0.7 or not h.get("cameraCount"):
                continue
            xx, zz = h["center"]
            u = (xx - x) * side + (zz - z) * forward
            lateral = abs((xx - x) * forward - (zz - z) * side)
            vx, vz = a["forecast"][0][0] - a["at"][0], a["forecast"][0][1] - a["at"][1]
            if not (xx * side > 1.5 and 1.2 < u < min(12.0, length) and lateral <= 1.6 and zz > z):
                continue
            # A short visual track can appear to travel away along the road
            # while still moving across the lane. Preserve both hypotheses
            # until the normal low-speed crossing checks take over.
            if max(-side * vx, -vz) < 0.5:
                continue
            return {
                "actor": a["id"],
                "distanceM": junction["distanceM"],
                "alongM": round(u, 2),
                "crossTrackM": round(lateral, 2),
            }


def update(memory, junction, actors, speed, now, station):
    """Bridge one missed exposure with the distance travelled on wheel odometry."""
    seen = inbound_reserve(junction, actors, speed)
    if seen:
        memory = (now, station + seen["distanceM"], seen)
    elif not memory or now - memory[0] > 0.3 or speed < 4 or station >= memory[1]:
        return None, None
    distance = memory[1] - station
    # The car can reach the junction before the linear forecast places
    # the other car there. Reserve the nose and half a control interval.
    usable = max(0.5, distance - 3.0 - 0.1 * speed)
    decel = min(8.5, speed**2 / (2 * usable))
    return memory, {**memory[2], "distanceM": distance, "decelMps2": decel, "coastingTrack": not seen}
