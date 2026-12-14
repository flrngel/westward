"""Rank checked maneuvers over the measured duration of one demonstrated change of speed."""

import itertools
import math

import numpy as np
from control_preferences import force
from motion_preferences import closest_distance
from preview_duration import observed_ticks
from observed_bends import follows_bend

from drivers.local_vision.action_values import NAMES
from drivers.local_vision.recovery_control import maneuver_command


def duration(speed, arc):
    """Truncate when the demonstrated braking or acceleration changes materially."""
    v = np.asarray([speed, *(p[2] for p in arc)])
    acceleration = np.diff(v) / 0.2
    initial = float(np.median(acceleration[:2]))
    for i in range(2, len(acceleration)):
        value = float(np.mean(acceleration[i - 1 : i + 1]))
        if abs(value - initial) > 1.0 or (
            initial * value < 0 and abs(initial) > 0.38 and abs(value) > 0.38
        ):
            return i
    return len(arc)


def target(
    row,
    actual,
    arc,
    applied,
    *,
    preview_limited=False,
    commands=None,
    measured_bend=False,
):
    if not arc or len(arc) != 15:
        return
    s, o, scene = row["modelInput"], row["observation"], row["roadScene"]
    menu = list(s["feasiblePaths"])
    bus = o["vehicle"]
    v = bus["wheelSpeedMps"]
    if (
        len(menu) < 2
        or not set(menu) <= set(NAMES)
        or v < 0
        or bus["gear"] != "D"
        or actual.get("indicator", "off") != "off"
        or actual.get("gear", "D") != "D"
        or s["road"].get("merging")
    ):
        return
    if abs(v) < 0.15 and max(p[2] for p in arc) < 0.36:
        return
    ticks = duration(v, arc)
    if preview_limited:
        # Add a separate censored label only when the demonstrated speed change
        # would otherwise extend past the end of all available lane previews.
        usable = observed_ticks(arc[:ticks], scene["plans"])
        if usable is None or v < 5:
            return
        ticks = usable
    if ticks < 3:
        return
    arc = arc[:ticks]
    if min(p[1] for p in arc) < -0.05:
        return
    if measured_bend:
        if not follows_bend(arc, scene["plans"]):
            return
    elif max(abs(p[0]) for p in arc) > 0.65:
        return
    plans = {p["name"]: p for p in scene["plans"] if p["allowed"] and p["name"] in menu}
    if set(plans) != set(menu):
        raise ValueError("Missing checked path")
    if (
        min(
            max(closest_distance(pt, p["path"]) for pt in arc)
            for n, p in plans.items()
            if n != "yield"
        )
        > 0.55
    ):
        return
    if commands is None:
        commands = {
            n: maneuver_command(
                n,
                p,
                bus,
                o["vision"],
                o["routeEstimate"],
                scene,
                o["surround"]["cornerHazard"],
            )
            for n, p in plans.items()
        }
    if commands[row["decisionInterval"]["maneuver"]] != applied:
        raise ValueError("Changed first pedal law")
    ef = force(actual, v)
    drag = 0.92 + 0.0024 * v * v - 9.81 * math.sin(math.radians(bus["pitchDeg"]))
    if abs(max(0.0, v + 0.2 * (ef - drag)) - arc[0][2]) > 0.21:
        return
    y = {}
    for n, p in plans.items():
        t, x, z = zip(*[(0, 0, 0), *p["timed"]], strict=True)
        e = []
        for j, (rx, rz, _) in enumerate(arc):
            k = (j + 1) * 0.2
            e.append(
                math.hypot(1.8 * (np.interp(k, t, x) - rx), np.interp(k, t, z) - rz)
            )
        y[n] = [
            abs(force(commands[n], v) - ef),
            float(np.average(e, weights=range(1, len(e) + 1))),
            abs(commands[n]["steer"] - actual["steer"]),
        ]
    pairs = []
    for a, b in itertools.permutations(menu, 2):
        p, d, steer = y[a]
        pp, dd, _ = y[b]
        if steer > 0.12:
            continue
        # All distances refer to the same measured, uninterrupted teacher motion.
        if (pp - p >= 1.15 and dd - d >= -0.12) or (dd - d >= 0.55 and pp - p >= -0.20):
            pairs.append([a, b])
    if not pairs:
        return
    return dict(
        reason="measured motion along the observed bend"
        if measured_bend
        else "time to end of observed road preview"
        if preview_limited
        else "observed time to change of acceleration",
        pairs=pairs,
        seconds=round(ticks * 0.2, 1),
        errors=y,
        travelM=arc[-1][1],
    )
