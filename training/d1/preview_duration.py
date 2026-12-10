"""Supervise control only through the last continuously verified part of the road preview."""

from motion_preferences import closest_distance


def observed_ticks(arc, plans):
    """A faster teacher may drive past the preview. Stop the label there without extrapolation."""
    forward = [
        p["path"]
        for p in plans
        if p["allowed"]
        and p["name"] not in ("yield", "back_off")
        and len(p["path"]) > 1
    ]
    if not forward or any(b[1] < a[1] - 0.03 for a, b in zip(arc, arc[1:])):
        return None
    # Require a monotone forward lane. A sharp corner or ended lane needs its own evidence.
    paths = [
        path
        for path in forward
        if all(b[1] >= a[1] - 0.02 for a, b in zip(path, path[1:]))
    ]
    if len(paths) != len(forward):
        return None
    end = max(p[-1][1] for p in paths)
    if arc[-1][1] <= end + 0.55:
        return None
    n = next((i for i, pt in enumerate(arc) if pt[1] > end), len(arc))
    if not 5 <= n < len(arc):
        return None
    if min(max(closest_distance(pt, p) for pt in arc[:n]) for p in paths) > 0.55:
        return None
    return n
