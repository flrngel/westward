"""Pure pursuit steering and low-speed motion in the initial vehicle frame."""

import math
from bisect import bisect_left

WHEELBASE_M = 2.8
REAR_AXLE_M = 1.38
STEERING_RATIO = 14.5
STEERING_LOCK_DEG = 450.0
RACK_RATE_DEG_S = 520.0


def requested_rack(preview, speed, x=0.0, z=0.0, heading=0.0):
    look = max(4.5, min(13.0, 4.2 + 0.52 * abs(speed)))
    sine, cosine = math.sin(heading), math.cos(heading)
    station = z + look * cosine
    i = bisect_left(preview, station, key=lambda point: point[1])
    if 0 < i < len(preview):
        x0, z0 = preview[i - 1]
        x1, z1 = preview[i]
        target_x = x0 + (x1 - x0) * (station - z0) / (z1 - z0)
    else:
        target_x = preview[0 if i == 0 else -1][0]
    dx, dz = target_x - x, station - z
    right = dx * cosine - dz * sine
    curvature = 2 * right / max(1.0, dx * dx + dz * dz)
    wheel = math.degrees(math.atan(WHEELBASE_M * curvature)) * STEERING_RATIO
    return min(STEERING_LOCK_DEG, max(-STEERING_LOCK_DEG, wheel))


def roll_forward(pose, preview, speed, distance, dt):
    """Move the centre of gravity from its actual pose while the rack slews."""
    x, z, heading, rack = pose
    target = requested_rack(preview, speed, x, z, heading)
    change = target - rack
    slew_time = min(dt, abs(change) / RACK_RATE_DEG_S)
    end_rack = rack + math.copysign(RACK_RATE_DEG_S * slew_time, change)
    mean_rack = end_rack + (rack - end_rack) * 0.5 * slew_time / dt
    turn = distance * math.tan(math.radians(mean_rack / STEERING_RATIO)) / WHEELBASE_M
    middle = heading + turn / 2
    side = REAR_AXLE_M * turn
    return (x + distance * math.sin(middle) + side * math.cos(middle),
            z + distance * math.cos(middle) - side * math.sin(middle),
            heading + turn, end_rack)
