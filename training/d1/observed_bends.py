"""Verify that a moving teacher follows a single observed forward lane through a bend."""

import math


def follows_bend(arc, plans):
    if len(arc) < 4 or max(abs(x) for x, _, _ in arc) <= 0.65 or arc[-1][1] < 5:
        return False
    trajectory = [(0.0, 0.0)] + [(x, z) for x, z, _ in arc]
    for p in plans:
        if not p["allowed"] or p["name"] in ("yield", "back_off"):
            continue
        path = p["path"]
        if len(path) < 3 or any(b[1] < a[1] for a, b in zip(path, path[1:])):
            continue
        best = True
        previous_along = -1.0
        tangents = []
        for (oldx, oldz), (x, z) in zip(trajectory, trajectory[1:]):
            ds = 0.0
            nearest = None
            for (ax, az), (bx, bz) in zip(path, path[1:]):
                dx, dz = bx - ax, bz - az
                length = math.hypot(dx, dz)
                if length < 0.01:
                    continue
                t = ((x - ax) * dx + (z - az) * dz) / length**2
                bounded = max(0.0, min(1.0, t))
                dist = math.hypot(x - ax - bounded * dx, z - az - bounded * dz)
                val = (dist, ds + bounded * length, math.atan2(dx, dz))
                if nearest is None or val[0] < nearest[0]:
                    nearest = val
                ds += length
            if (
                nearest is None
                or nearest[0] > 0.45
                or nearest[1] < previous_along - 0.02
                or nearest[1] > ds - 0.02
            ):
                best = False
                break
            previous_along = nearest[1]
            if math.hypot(x - oldx, z - oldz) > 0.15:
                heading = math.atan2(x - oldx, z - oldz)
                if abs(heading) > math.radians(35) or abs(
                    heading - nearest[2]
                ) > math.radians(10):
                    best = False
                    break
                tangents.append(nearest[2])
        if (
            best
            and len(tangents) >= 3
            and max(abs(t) for t in tangents) >= math.radians(5)
        ):
            return True
    return False
