"""Infer partial maneuver preferences from demonstrated pedals and independent wheel motion."""

import math

from motion_preferences import closest_distance

from drivers.local_vision.action_values import NAMES
from drivers.local_vision.recovery_control import maneuver_command


def force(command, speed):
    return (
        command["throttle"] * (0.92 + 4.8 * max(0.18, 1 - abs(speed) / 54))
        - 8.5 * command["brake"]
    )


def target(row, actual, future, selected_command):
    if not future or len(future) < 5:
        return
    s, o, sc = row["modelInput"], row["observation"], row["roadScene"]
    v = o["vehicle"]["wheelSpeedMps"]
    menu = s["feasiblePaths"]
    if (
        len(menu) < 2
        or any(n not in NAMES for n in menu)
        or v < -0.05
        or o["vehicle"]["gear"] != "D"
    ):
        return
    if (
        actual.get("indicator", "off") != "off"
        or actual.get("gear", "D") != "D"
        or s["road"].get("merging")
    ):
        return
    plans = {p["name"]: p for p in sc["plans"] if p["allowed"] and p["name"] in menu}
    if set(plans) != set(menu):
        raise ValueError("Incomplete actuator menu")
    cmd = {
        n: maneuver_command(
            n,
            p,
            o["vehicle"],
            o["vision"],
            o["routeEstimate"],
            sc,
            o["surround"]["cornerHazard"],
        )
        for n, p in plans.items()
    }
    if cmd[row["decisionInterval"]["maneuver"]] != selected_command:
        raise ValueError("Counterfactual pedals differ from the applied control law")
    if (
        min(
            max(closest_distance(a, p["path"]) for a in future[:5])
            for n, p in plans.items()
            if n != "yield"
        )
        > 0.55
    ):
        return
    if max(abs(a[0]) for a in future[:5]) > 0.6:
        return
    requested = force(actual, v)
    cmd_force = {n: force(c, v) for n, c in cmd.items()}
    # Derive net acceleration using the bus pitch and rolling/air resistance.
    loss = (
        -9.81 * math.sin(math.radians(o["vehicle"]["pitchDeg"])) + 0.92 + 0.0024 * v * v
    )
    speed_error = [
        abs(max(0.0, v + (requested - loss) * t) - future[i][2])
        for i, t in ((0, 0.2), (2, 0.6), (4, 1.0))
    ]
    if max(speed_error) > 0.82 or speed_error[0] > 0.21:
        return
    error = {n: abs(f - requested) for n, f in cmd_force.items()}
    # Stopped cars can stay still under different brake forces. Their numerical
    # pedal values provide no evidence that one stationary maneuver is preferable.
    if v < 0.25 and max(a[2] for a in future[:5]) < 0.35:
        return
    compatible = [
        n for n, e in error.items() if e <= 0.65 and e <= min(error.values()) + 0.35
    ]
    incompatible = [
        n for n, e in error.items() if e >= min(error.values()) + 1.3 and e >= 1.55
    ]
    if not compatible or not incompatible:
        return
    for n in compatible:
        if abs(cmd[n]["steer"] - actual["steer"]) > 0.12:
            return
    return {
        "reason": "measured actuator preference",
        "compatible": compatible,
        "incompatible": incompatible,
        "forceError": error,
        "measuredWheelError": speed_error,
        "weight": 1.0,
    }
