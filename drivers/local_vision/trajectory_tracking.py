"""Pure pursuit steering and low-speed motion in the initial vehicle frame."""

import math
from bisect import bisect_left

WHEELBASE_M = 2.8
REAR_AXLE_M = 1.38
STEERING_RATIO = 14.5
STEERING_LOCK_DEG = 450.0
RACK_RATE_DEG_S = 520.0


def turn_rack(preview, apex_ahead, x, z, heading):
    """Follow distance along a turning lane, including an exit facing across the windshield."""
    sine, cosine = math.sin(heading), math.cos(heading)
    rear_x, rear_z = x - REAR_AXLE_M * sine, z - REAR_AXLE_M * cosine
    # See the receiving arm early enough to slew the rack on entry. Shorten
    # the lookahead at the apex to follow the first metres of the exit lane.
    to_apex = apex_ahead - math.hypot(x, z)
    look = 4.0 + 5.5 * min(1.0, max(0.0, (to_apex + 1.0) / 3.0))
    # Start at the projection of the rear axle, then walk the ordered lane.
    # A constant forward-coordinate slice can miss the entire receiving arm.
    best = math.inf
    start_index, start_fraction = 0, 0.0
    for i, ((ax, az), (bx, bz)) in enumerate(zip(preview, preview[1:])):
        dx, dz = bx - ax, bz - az
        projection = ((rear_x - ax) * dx + (rear_z - az) * dz) / max(1e-8, dx*dx + dz*dz)
        fraction = max(0.0, min(1.0, projection))
        error = (ax + fraction * dx - rear_x)**2 + (az + fraction * dz - rear_z)**2
        if error < best:
            best, start_index, start_fraction = error, i, fraction
    tx, tz = preview[-1]
    for i in range(start_index, len(preview) - 1):
        ax, az = preview[i]
        bx, bz = preview[i + 1]
        fraction = start_fraction if i == start_index else 0.0
        length = math.hypot(bx - ax, bz - az)
        remaining = length * (1 - fraction)
        if look <= remaining:
            fraction += look / length
            tx, tz = ax + fraction * (bx - ax), az + fraction * (bz - az)
            break
        look -= remaining
    dx, dz = tx - rear_x, tz - rear_z
    curvature = 2 * (dx * cosine - dz * sine) / max(1.0, dx*dx + dz*dz)
    wheel = math.degrees(math.atan(WHEELBASE_M * curvature)) * STEERING_RATIO
    return min(STEERING_LOCK_DEG, max(-STEERING_LOCK_DEG, wheel))


def requested_rack(preview, speed, x=0.0, z=0.0, heading=0.0, *, apex_ahead=None):
    if apex_ahead is not None:
        return turn_rack(preview, apex_ahead, x, z, heading)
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


def roll_forward(pose, preview, speed, distance, dt, *, apex_ahead=None):
    """Move the centre of gravity from its actual pose while the rack slews."""
    x, z, heading, rack = pose
    target = requested_rack(preview, speed, x, z, heading, apex_ahead=apex_ahead)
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
