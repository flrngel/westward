"""Regularize isolated lane-center bends without moving any observed road edge."""

import hashlib
import math

from safetensors import safe_open

FILE = "lane-curvature.safetensors"
SCHEMA = "westward-lane-curvature-v1"
LIMIT = 0.18


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["gain"]:
            raise ValueError("Incompatible lane curvature calibration")
        gain = f.get_tensor("gain")
    if (
        gain.shape not in ((3,), (4,), (5,), (6,))
        or not all(0 <= v <= 0.5 for v in gain)
        or (len(gain) >= 5 and any(v > 0.35 for v in gain[-2:]))
    ):
        raise ValueError("Invalid curvature gains")
    return tuple(map(float, gain))


def sections(lane):
    """Linear interpolation in physical distance, even at uneven station spacing."""
    if len(lane) < 6 or abs(lane[0][0]) > 0.7:
        return
    for i in range(1, 5):
        x, z, left, right, ls, rs = lane[i]
        a, b = lane[i - 1][:2]
        c, e = lane[i + 1][:2]
        if (
            not b + 2.5 < z < e - 2.5
            or min(x - left, right - x) < 1.27
            or max(abs(x - a) / (z - b), abs(c - x) / (e - z)) > 0.25
        ):
            continue
        y = a + (z - b) / (e - b) * (c - a)
        if abs(y - x) < 0.025 or abs(y - x) > 0.6 or min(y - left, right - y) < 1.25:
            continue
        if rs == "mapped width from median":
            kind = 0
        elif "route prior" in (ls, rs):
            kind = 1
        else:
            kind = 2
        yield i, kind, y - x


def inertial_sections(lane, vehicle):
    """Use short, nearly straight sections with agreement between rack and gyro."""
    from .trajectory_tracking import STEERING_RATIO, WHEELBASE_M

    v = vehicle["wheelSpeedMps"]
    if not 3 < v < 18 or len(lane) < 6 or abs(lane[0][0]) > 0.55:
        return
    yaw = math.radians(vehicle["yawRateDegS"]) / v
    rack = math.tan(math.radians(vehicle["rackDeg"] / STEERING_RATIO)) / WHEELBASE_M
    if abs(yaw - rack) > 0.012 or abs(yaw * v * v) > 2.1:
        return
    for i in range(1, 5):
        x, z, left, right, _ls, _rs = lane[i]
        if (
            not 2.5 < z <= min(12.0, 1.35 * v + 3.0)
            or abs(yaw * z) > 0.15
            or min(x - left, right - x) < 1.27
        ):
            continue
        # Local constant-curvature arc through the measured vehicle centre.
        lead = yaw * z * z / (1.0 + math.sqrt(1.0 - (yaw * z) ** 2))
        if abs(lead - x) > 0.65 or min(lead - left, right - lead) < 1.25:
            continue
        yield i, int(z > v), lead


def away_from_motion(vehicle, z, x, step):
    from .trajectory_tracking import STEERING_RATIO, WHEELBASE_M

    if vehicle is None or not 1 < vehicle["wheelSpeedMps"] < 9:
        return False
    yaw = math.radians(vehicle["yawRateDegS"]) / vehicle["wheelSpeedMps"]
    rack = math.tan(math.radians(vehicle["rackDeg"] / STEERING_RATIO)) / WHEELBASE_M
    if abs(yaw - rack) > 0.012 or max(abs(yaw * z), abs(rack * z)) > 0.15:
        return False
    # Do not attenuate a correction that either independent curvature
    # measurement says would bring the path closer to the current arc.
    for curvature in (yaw, rack):
        lead = curvature * z * z / (1 + math.sqrt(1 - (curvature * z) ** 2))
        if abs(x + step - lead) <= abs(x - lead):
            return False
    return True


def inward(vehicle, z, x, mid):
    """Fuse only a spatial shift corroborated by both wheel and gyro."""
    from .trajectory_tracking import STEERING_RATIO, WHEELBASE_M

    if vehicle is None or not 1 < vehicle["wheelSpeedMps"] < 18 or abs(x) > 0.65 or mid == x:
        return
    v = vehicle["wheelSpeedMps"]
    yaw = math.radians(vehicle["yawRateDegS"]) / v
    rack = math.tan(math.radians(vehicle["rackDeg"] / STEERING_RATIO)) / WHEELBASE_M
    if (
        z > min(12.0, 1.35 * v + 3.0)
        or abs(yaw - rack) > 0.012
        or max(abs(yaw * z), abs(rack * z)) > 0.15
        or abs(yaw * v * v) > 2.1
    ):
        return
    arcs = [k * z * z / (1 + math.sqrt(1 - (k * z) ** 2)) for k in (yaw, rack)]
    if not all((lead - mid) * (mid - x) > 0 and abs(lead - mid) < 0.60 for lead in arcs):
        return
    # Use the nearer of the two measurements to avoid extrapolating
    # through either estimate during a steering transition.
    return min(arcs, key=lambda lead: abs(lead - mid)) - mid


def regularize(lane, gain, vehicle=None):
    # Read all stencils from the original samples. With each gain bounded
    # by one half the highest frequency cannot have its sign reversed.
    result = lane.copy()
    for i, kind, residual in sections(lane):
        x = lane[i][0]
        step = min(LIMIT, max(-LIMIT, gain[kind] * residual))
        # A spatial average can pull an aligned center toward an isolated
        # near-edge observation. Learn how much to retain on the first
        # two samples. Never change an edge or exceed the original move.
        if len(gain) in (4, 6) and i <= 2 and away_from_motion(vehicle, lane[i][1], x, step):
            weight = min(1.0, max(0.0, 9.0 - vehicle["wheelSpeedMps"]))
            step *= 1.0 - weight * (1.0 - gain[3])
        if len(gain) == 6:
            z, left, right = lane[i][1:4]
            mid = round(x + step, 2)
            delta = inward(vehicle, z, x, mid)
            if delta:
                u = min(1.0, max(0.0, 0.5 + z - vehicle["wheelSpeedMps"]))
                weight = gain[4] * (1 - u) + gain[5] * u
                move = mid + weight * delta - x
                step = min(LIMIT, right - x - 1.25, max(-LIMIT, left - x + 1.25, move))
        result[i] = [round(x + step, 2), *lane[i][1:]]
    if len(gain) == 5:
        for i, group, lead in inertial_sections(lane, vehicle):
            x = lane[i][0]
            mid = result[i][0]
            step = mid + gain[group + 3] * (lead - mid) - x
            result[i] = [round(x + min(LIMIT, max(-LIMIT, step)), 2), *lane[i][1:]]
    return result
