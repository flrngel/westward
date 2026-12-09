"""Predict the ego footprint during a merge from wheel and inertial measurements."""

import json
import math
from pathlib import Path

from .trajectory_tracking import RACK_RATE_DEG_S, STEERING_RATIO, requested_rack

FRONT, REAR, WB = 1.42, 1.38, 2.8
PARAMS = None


def advance(pose, preview, start_speed, end_speed, seconds):
    """Advance the measured rack, yaw rate, and lateral velocity on the camera path."""
    global PARAMS
    if PARAMS is None:
        PARAMS = json.loads(
            Path(__file__).with_name("merge-dynamics.json").read_text()
        )["parameters"]
    cf, cr, moment, friction, lower, upper = PARAMS
    gf = 9.81 * REAR / WB * friction
    gr = 9.81 * FRONT / WB * friction
    x, z, h, rack, yaw, side = pose
    count = max(1, round(seconds * 60))
    dt = seconds / count
    target = requested_rack(preview, start_speed, x, z, h)
    for k in range(count):
        v = start_speed + (end_speed - start_speed) * (k + 1) / count
        rack += max(-RACK_RATE_DEG_S * dt, min(RACK_RATE_DEG_S * dt, target - rack))
        delta = math.radians(rack / STEERING_RATIO)
        rolling = v * math.tan(delta) / WB
        blend = min(1.0, max(0.0, (v - lower) / (upper - lower)))
        if blend:
            vf = (
                gf
                * math.tanh(cf * (delta - math.atan2(side + FRONT * yaw, v)) / gf)
                * math.cos(delta)
            )
            vr = gr * math.tanh(-cr * math.atan2(side - REAR * yaw, v) / gr)
            dyn_yaw = yaw + dt * moment * (FRONT * vf - REAR * vr)
            dyn_side = side + dt * (vf + vr - v * yaw)
            yaw = rolling + blend * (dyn_yaw - rolling)
            side = REAR * rolling + blend * (dyn_side - REAR * rolling)
        else:
            yaw, side = rolling, REAR * rolling
        mid = h + yaw * dt / 2
        x += dt * (v * math.sin(mid) + side * math.cos(mid))
        z += dt * (v * math.cos(mid) - side * math.sin(mid))
        h += yaw * dt
    return x, z, h, rack, yaw, side
