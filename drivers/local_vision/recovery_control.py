"""Translate a maneuver into the recovery experiment's control targets."""

import math

from .cruise import MPS_PER_MPH, following_speed_after_step
from .trajectory_planner import SERVICE_DECEL, pedal_acceleration, signal_speed_after_step
from .trajectory_tracking import STEERING_LOCK_DEG, requested_rack


def maneuver_command(choice, plan, vehicle, vision, nav, scene, corner):
    """Convert a feasible D1 maneuver into the next 200 ms of physical controls."""
    speed, closing, signal = vehicle["wheelSpeedMps"], vision["closingMps"], scene["signal"]
    target = plan["targetMps"]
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
        steer = requested_rack(path, speed, apex_ahead=plan.get("turnApexAheadM")) / STEERING_LOCK_DEG
    uphill = -9.81 * math.sin(math.radians(vehicle["pitchDeg"])) * (-1 if wanted == "R" else 1)
    acceleration = pedal_acceleration(abs(speed), abs(target))
    if choice == "track_lane":
        acceleration = plan["firstAccelerationMps2"]
    if choice == "yield":
        ttc = vision["timeToContactS"]
        imminent = (ttc is not None and 0 <= ttc < 1.25) or any(
            p["conflict"] and p["conflict"]["timeS"] <= 1 for p in scene["plans"] if p["name"] == "proceed"
        )
        acceleration = -8.5 if imminent else -SERVICE_DECEL
        # For distant predicted vehicle conflicts, start braking now,
        # with margin for a stronger stop after the next camera exposure.
        primary = scene["plans"][1]
        conflict = primary["conflict"]
        if (not imminent and conflict and conflict["timeS"] >= 1.5 and not corner
                and not signal["continueOnAmber"] and scene["stopPositionM"] is None
                and (ttc is None or ttc > 3.) and speed > 3.5):
            car = next(a for a in scene["actors"] if a["id"] == conflict["actor"])
            if car["kind"] in ("car", "truck", "bus") and not car.get("cycleAmbiguous"):
                travel = next((z for t, _, z in primary["timed"] if t >= conflict["timeS"]), 0)
                available = travel - .4 * speed - 2.7
                if available > 0 and speed**2 / (2*available) < 4.5:
                    acceleration = -max(1.55, min(SERVICE_DECEL, speed**2 / (2*available)))
    line = plan.get("stopBeforeM", scene["stopPositionM"])
    # A fluctuating distant range can otherwise turn a throttle command
    # into full service braking on a single exposure. Ease into braking
    # only when the available distance still covers a stationary lead
    # after the next sample. Keep stop lines and the independent
    # confirmed-lead reserve below as hard acceleration bounds.
    gap = vision["frontGapM"]
    if (choice in ("proceed", "follow", "slow_for_traffic") and target > 1.25 and speed > 2
            and target < speed and not corner and not plan.get("brakeReserveAfterS")
            and gap is not None and line is None and speed < nav["curveSpeedMph"] * MPS_PER_MPH
            and gap > 2.7 + .65 * speed + speed**2 / (2*4.5)):
        onset = min(-.85, vehicle["longitudinalAccelMps2"] - 1.1)
        acceleration = max(acceleration, onset)
    if wanted == "D" and speed > 0 and line is not None:
        # Tracking a falling speed target with proportional feedback leaves
        # a speed error throughout braking. Apply the deceleration needed to
        # preserve the stop-line envelope during this actual pedal interval.
        next_speed = signal_speed_after_step(line, speed, 0.2)
        acceleration = min(acceleration, (next_speed - speed) / 0.2)
    if wanted == "D" and speed > .5 and closing is not None and closing > .5:
        gap = vision["frontGapM"]
        main = vision["mainLead"]
        wide = vision["wideLead"]
        confirmed = (main and wide and abs(main["gapM"]-gap)<1 and abs(wide["gapM"]-gap)<1)
        if confirmed and not choice.startswith("change_"):
            reserve = following_speed_after_step(speed, gap, max(0., speed-closing), .2)
            acceleration = min(acceleration, max(-8.5, (reserve-speed)/.2))
    if plan.get("observedQueueDeparture") is not None:
        # Retain stopping room even if the photographed leader immediately stops.
        vbound = following_speed_after_step(max(0., speed), gap, 0., .2)
        acceleration = min(acceleration, (vbound - max(0., speed)) / .2)
    force = acceleration + uphill + 0.92 + 0.0024 * speed**2
    throttle = (
        min(0.95, max(0.0, force / (0.92 + 4.8 * max(0.18, 1 - abs(speed) / 54))))
        if abs(target) > 0.10
        else 0.0
    )
    brake = min(1.0, max(0.0, -force / 8.5)) if abs(target) > 0.10 or abs(speed) > 0.15 else 0.92
    if shifting:
        throttle, brake = 0.0, 0.92
    command = dict(steer=round(steer, 4), throttle=round(throttle, 4), brake=round(brake, 4))
    if plan["indicator"] != "off":
        command["indicator"] = plan["indicator"]
    if wanted != gear:
        command["gear"] = wanted
    return command
