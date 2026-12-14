"""Convert a checked trajectory into the next 200 ms vehicle command."""

import math

from .trajectory_planner import DRIVE_ACCEL, SERVICE_DECEL, signal_speed_after_step
from .trajectory_tracking import STEERING_LOCK_DEG, requested_rack


def candidate_command(plan, scene, vehicle, vision):
    choice = plan["name"]
    target = plan["targetMps"]
    speed = vehicle["wheelSpeedMps"]
    gear = vehicle["gear"]
    # Come to rest before shifting; continue to hold the brake during a shift.
    wanted = "R" if choice == "back_off" else "D"
    shifting = gear != wanted
    if shifting and abs(speed) > 0.055:
        wanted = gear
    path = plan["path"]
    if choice == "back_off" or shifting or (choice == "yield" and abs(speed) < 0.1):
        steer = 0.0
    else:
        steer = (
            requested_rack(path, speed, apex_ahead=plan.get("turnApexAheadM"))
            / STEERING_LOCK_DEG
        )
    uphill = (
        -9.81
        * math.sin(math.radians(vehicle["pitchDeg"]))
        * (-1 if wanted == "R" else 1)
    )
    acceleration = max(
        -SERVICE_DECEL, min(DRIVE_ACCEL, 1.20 * (abs(target) - abs(speed)))
    )
    if choice == "yield":
        ttc = vision["timeToContactS"]
        imminent = (ttc is not None and 0 <= ttc < 1.25) or any(
            p["conflict"] and p["conflict"]["timeS"] <= 1
            for p in scene["plans"]
            if p["name"] == "proceed"
        )
        acceleration = -8.5 if imminent else -SERVICE_DECEL
    line = plan.get("stopBeforeM", scene["stopPositionM"])
    if wanted == "D" and speed > 0 and line is not None:
        # Tracking a falling speed target with proportional feedback leaves
        # a speed error throughout braking. Apply the deceleration needed to
        # preserve the stop-line envelope during this actual pedal interval.
        next_speed = signal_speed_after_step(line, speed, 0.2)
        acceleration = min(acceleration, (next_speed - speed) / 0.2)
    force = acceleration + uphill + 0.92 + 0.0024 * speed**2
    throttle = (
        min(0.78, max(0.0, force / (0.92 + 4.8 * max(0.18, 1 - abs(speed) / 54))))
        if abs(target) > 0.10
        else 0.0
    )
    brake = (
        min(1.0, max(0.0, -force / 8.5))
        if abs(target) > 0.10 or abs(speed) > 0.15
        else 0.92
    )
    if shifting:
        throttle, brake = 0.0, 0.92
    command = dict(
        steer=round(steer, 4), throttle=round(throttle, 4), brake=round(brake, 4)
    )
    if plan["indicator"] != "off":
        command["indicator"] = plan["indicator"]
    if wanted != gear:
        command["gear"] = wanted
    return command
