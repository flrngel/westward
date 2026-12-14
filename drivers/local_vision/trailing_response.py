"""Response of a checked D1 through trajectory when tracking traffic in front."""

import hashlib
import math

from safetensors import safe_open

FILE = "trailing-response.safetensors"
SCHEMA = "westward-trailing-response-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return None
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["gain"]:
            raise ValueError("Incompatible trailing response checkpoint")
        gain = f.get_tensor("gain")
    if gain.shape in ((5,), (6,)):
        if (
            not all(math.isfinite(k) for k in gain)
            or not 0.8 <= gain[0] <= 1.6
            or not 0 <= gain[1] <= 1.6
            or abs(gain[2]) > 0.65
            or abs(gain[3]) > 0.35
            or abs(gain[4]) > 0.65
            or (len(gain) == 6 and not 0 <= gain[5] <= 1)
        ):
            raise ValueError("Invalid smooth response")
        return tuple(map(float, gain))
    if gain.shape not in ((1,), (2,)) or not 0.8 <= gain[0] <= 2.4:
        raise ValueError("Invalid trailing response gain")
    if gain.shape == (1,):
        return float(gain[0])
    if not 0 <= gain[1] <= 1.6:
        raise ValueError("Invalid trailing response slope")
    return tuple(map(float, gain))


def confirmed(vision):
    """Require both windshield cameras to agree with the current range."""
    gap = vision["frontGapM"]
    return gap is not None and all(
        lead and abs(lead["gapM"] - gap) < 1 for lead in (vision["mainLead"], vision["wideLead"])
    )


def smooth_gain(coefficients, measured, speed, target, vision=None):
    """Interpolate from low speed tracking and meet maximum acceleration continuously."""
    from .reserve_response import SATURATION_ERROR

    if target < 5 or target <= speed or target - speed >= SATURATION_ERROR:
        return None
    base, inertia, wheel, demand, lag = coefficients[:5]
    fraction = measured / 3.55
    raw = (
        base
        + inertia * fraction
        + wheel * (speed - 7) / 7
        + demand * (max(6.0, target) - speed - 2) / 2
        + lag * min(1.0, max(0.0, 1.0 - fraction)) ** 2
    )
    # Interpolate acceleration, since blending gains can *lower* the pedal
    # command as a target leaves the low-speed tracking regime.
    floor = max(0.0, 1.2 * (5.0 - speed))
    demand_at_speed = max(floor, (max(6.0, target) - speed) * min(2.4, max(0.8, raw)))
    if target < 6.0:
        start = max(5.0, speed)
        demand_at_speed = floor + (target - start) / (6.0 - start) * (demand_at_speed - floor)
    gain = min(2.4, demand_at_speed / (target - speed))
    if len(coefficients) == 6 and vision is not None and measured > 0 and confirmed(vision):
        # Preserve part of the current acceleration while demand is still
        # positive. Blend away at the low-speed switch and let the ordinary
        # pedal clamp bound the result. The planner sweeps the same response.
        carry = min(2.4, min(3.55, measured) / (target - speed))
        gain += coefficients[5] * min(1.0, target - 5.0) * max(0.0, carry - gain)
    return gain


def eligible(packet, target, line, occupied, *, smooth=False):
    speed = packet["vehicle"]["wheelSpeedMps"]
    # Never reduce braking, change the speed limit or delay acceleration on
    # open road. Leave turns and controlled approaches on their original law.
    return (
        not occupied
        and line is None
        and packet["vision"]["frontGapM"] is not None
        and target >= 5
        and 0 <= speed < target
        and (
            target - speed < 3.55 / 0.8
            if smooth
            else min(3.55, 2.4 * (target - speed)) - 1.2 * (target - speed) > 0.08
        )
    )
