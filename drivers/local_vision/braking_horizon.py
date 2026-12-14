"""Stop within visible pavement when the next camera exposure has not yet arrived."""

import math

import numpy as np


def endpoint(actor, alternate=False):
    shape = actor["footprint"]
    x, z = shape["center"]
    if alternate:
        forecast = actor["unimpededForecast"]
    elif actor.get("motionQuarterSeconds"):
        dx, dz, _ = actor["motionQuarterSeconds"][-1]
        return x + dx, z + dz
    else:
        forecast = actor["forecast"]
    if not forecast:
        return x, z
    # Match the linear forecast used by the swept-body planner up to three seconds.
    dx = forecast[0][0] - actor["at"][0]
    dz = forecast[0][1] - actor["at"][1]
    return x + 3 * dx, z + 3 * dz


def later_stop_clear(path, actors):
    """After the last 3 s camera forecast, use expanding reachable sets until rest."""
    for a in actors:
        shape = a["footprint"]
        radius = 0.5 * math.hypot(shape["widthM"], shape["lengthM"])
        # Circumscribe both entire vehicles, plus exposure age and pose uncertainty.
        radius += math.hypot(2.33, 1.04) + 0.65 + a.get("poseAllowanceM", 0.0)
        points = [endpoint(a)]
        if a.get("unimpededForecast"):
            points.append(endpoint(a, True))
        x, z = shape["center"]
        # Bound movement in any direction, including braking or turning, between samples.
        vmax = max(27.0, *(math.hypot(tx - x, tz - z) / 3 + 8 for tx, tz in points))
        for t, px, pz, _ in path:
            if t <= 3:
                continue
            dt = t - 3
            reach = radius + vmax * (dt + 0.1 + max(0.0, a["ageS"])) + 4.5 * dt**2
            if any(math.hypot(px - tx, pz - tz) <= reach for tx, tz in points):
                return False
    return True


def ahead_of_reference(trace, speeds, t, plans):
    """Compare progress at the same physical time, before the contingent brake."""
    j = round(t * 10) - 1
    z = trace[j][2]
    v = speeds[j]
    for p in plans:
        if not p["allowed"] or p["name"] in (
            "back_off",
            "abort_change",
            "change_left",
            "change_right",
            "clear_rear",
        ):
            continue
        q = np.array([[0.0, 0.0, 0.0], *p["timed"]])
        if len(q) < 2:
            return False
        old = np.interp(t, q[:, 0], q[:, 2])
        old_v = (old - np.interp(t - 0.2, q[:, 0], q[:, 2])) / 0.2
        if z - old < max(0.1, 0.2 * t) or v - old_v < 0.45:
            return False
    return True
