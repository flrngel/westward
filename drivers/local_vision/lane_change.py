"""Evaluate a lane change against the pre-trip lane permissions and live camera observations."""

import math

from .road_scene import GROUND, WALK, YELLOW, cell_at, path_axes


def lane_offset(options, side, reach):
    if not side:
        return 0.0
    pieces = [p for p in options if p["range"][1] > 0.05 and p["range"][0] < reach]
    if not pieces or any(side not in p["shifts"] for p in pieces) or pieces[-1]["range"][1] < reach:
        return None
    return side * min(p["pitch"] for p in pieces)


def approach_x(lane, z, offset, speed, *, lateral_limit=3.0):
    # A lane change starts from the actual ego centre and heading. Replan the
    # remaining displacement as the vehicle moves laterally.
    center = path_axes(lane, z)[0] + offset
    reach = max(6.0, min(24.0, 7.0 + 1.0 * abs(speed)), 4.0 * abs(path_axes(lane, 0)[0] + offset))
    # Bound the initial lateral acceleration of the cubic shift at
    # traffic speed. Recompute from the remaining offset at each exposure.
    delta = abs(path_axes(lane, 0)[0] + offset)
    reach = max(reach, min(30., abs(speed) * math.sqrt(6 * delta / lateral_limit)))
    u = min(1.0, max(0.0, z / reach))
    return center * u * u * (3.0 - 2.0 * u)


def check_change(lane, offset, grid, actors, speed, forecast_intersection, *, adjustment=0.0, forward_room=False, rear_divider=None,
                 stopped_return=False, check_forward_gap=False):
    ahead = max(15.0, min(26.0, 10.0 + abs(speed)))
    # Sightline from side/repeater views must cover the receiving lane.
    # Several metres further ahead may be hidden by the very car being passed.
    ground = 0
    for z in (3, 5, 7, 9, 12):
        x = path_axes(lane, z)[0] + offset + adjustment
        samples = [cell_at(grid, x + dx, z) for dx in (-0.75, 0, 0.75)]
        if WALK in samples or YELLOW in samples:
            return "protected lane boundary"
        ground += all(c in GROUND for c in samples)
    if ground < 3:
        return "adjacent lane unverified"
    target = path_axes(lane, 0)[0] + offset
    if sum(cell_at(grid, target + dx, z) in GROUND for dx in (-0.6, 0, 0.6) for z in (-5, -7)) < 3:
        return "rear visibility insufficient"
    for a in actors:
        x, z = a["at"]
        if abs(x - target) > 2.35 or not -20 < z < 3:
            continue
        closing = (a["forecast"][0][1] - z - speed) if a["forecast"] else 0
        if z > -7 - max(0.0, closing) * 2.2:
            if stopped_return:
                from .taper_return import stopped_behind
                if stopped_behind(a):
                    continue
            if rear_divider is not None:
                from .rear_lane_boundary import separated
                markings,side=rear_divider
                if separated(a,lane,markings,side,speed):
                    # This is a following car in the lane we are leaving. It remains in the full swept-body collision test.
                    continue
            return "vehicle in adjacent gap"
    # On an optional overtake, a vehicle in the receiving lane may stop
    # during the merge. Its current speed is not a guaranteed opening.
    if abs(offset) > 1.5 or forward_room or check_forward_gap:
        for actor in actors:
            shape = actor["footprint"]
            x, z = shape["center"]
            if actor["kind"] not in ("car", "truck", "bus") or not 3 < z < ahead + 12:
                continue
            if abs(x - path_axes(lane, z)[0] - offset) > 1.1 + shape["widthM"]/2:
                continue
            vz = actor["forecast"][0][1] - actor["at"][1] if actor["forecast"] else 0
            back = z - shape["lengthM"]/2 - 2.33
            if back + max(0., vz)**2 / (2 * 6.0) < 2.7 + max(0., speed)*.55 + speed**2 / (2 * 3.4):
                return "insufficient forward stopping gap in receiving lane"
    sweep = []
    for i in range(1, 19):
        z = ahead * i / 18
        x = approach_x(lane, z, offset + adjustment, speed)
        tangent = math.atan2(approach_x(lane, z + 0.5, offset + adjustment, speed) - x, 0.5)
        if any(cell_at(grid, x + dx, z) in (WALK, YELLOW) for dx in (-0.92, 0, 0.92)):
            return "protected lane boundary"
        sweep.append([3.0, x, z, tangent])
    # A parked obstruction can block the complete spatial maneuver. A moving
    # actor occupies a location at a particular time; the planner checks it
    # against the actual acceleration-limited trajectory and its braking room.
    stationary = [a for a in actors if all(math.dist(a["at"], p) <= 0.35 for p in a["forecast"])]
    if stationary and forecast_intersection(sweep, stationary):
        return "lane change path occupied"
    return None


def inset_merge(lane, grid, actors, speed, forecast_intersection, *, forward_room=False):
    """Find a path inside the receiving lane if its centre approach clips paint."""
    ahead = max(15.0, min(26.0, 10.0 + abs(speed)))
    sections = [path_axes(lane, ahead * i / 18) for i in range(1, 19)]
    for adjustment in (0.35, -0.35):
        # Protect both body sides with at least 10 cm extra clearance after
        # settling into this lane. The rear-traffic check stays lane-centred.
        if any(min(center + adjustment - left, right - center - adjustment) < 1.09
               for center, left, right in sections):
            continue
        if check_change(lane, 0, grid, actors, speed, forecast_intersection, adjustment=adjustment, forward_room=forward_room) is None:
            return adjustment
    return 0.0
