"""A short extension of D1's active intent when only the speed target changed or it timed out."""

import hashlib

from safetensors import safe_open

FILE = "through-interval.safetensors"
SCHEMA = "westward-through-interval-v1"
CHOICES = [
    (time_gap, headway, ticks)
    for time_gap, headway in ((4.5, 1.5), (3.5, 1.25), (2.5, 0.8))
    for ticks in (6, 8, 10, 12)
]


def identity(path):
    digest = hashlib.sha256()
    for p in sorted(path.glob("*.safetensors")):
        if p.name != FILE:
            digest.update(hashlib.sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def load(path):
    if not (path / FILE).exists():
        return None
    with safe_open(path / FILE, framework="numpy") as f:
        if f.metadata() != {"schema": SCHEMA, "base": identity(path)}:
            raise ValueError("Different parent policy for intent calibration")
        choice = tuple(f.get_tensor("setting").tolist())
    if choice not in CHOICES and choice not in STOP_CHOICES:
        raise ValueError("Unsupported intent duration or range")
    return choice


def eligible(setting, state, context, gap, ttc):
    horizon, headway, _ = setting[:3]
    road = state["road"]
    speed = state["vehicle"]["speedMph"] * 0.44704
    line = road["stopLineAheadM"]
    if (
        any(
            context[k]
            for k in (
                "hazards",
                "crossing",
                "clearing",
                "amber",
                "constraint",
                "occluded",
                "close",
                "imminent",
            )
        )
        or context["signal"] in ("red", "amber")
        or set(state["feasiblePaths"]) != {"yield", "proceed"}
        or road["plannedStopLineAheadM"] is not None
        or speed <= 2
        or (line is not None and line <= max(20, horizon * speed))
        or (ttc is not None and ttc <= horizon)
        or (gap is not None and gap <= max(8, headway * speed + 2.7))
    ):
        return False
    return not any(
        a["kind"] not in ("car", "bus", "truck")
        and abs(a["rightForwardM"][0]) < 4
        and -2 <= a["rightForwardM"][1] <= 32
        for a in state["nearbyRoadUsers"]
    )


# The first three entries preserve an existing through calibration. The last
# entry bounds how close to a bar a textual countdown may be ignored.
STOP_CHOICES = [(3.5, 1.25, 12, distance) for distance in (6, 10, 15, 20)]


def same_stop(prior, state, context, elapsed, minimum, gap, ttc):
    """The phrase changes by tenths of a meter while the actual intent stays the same."""
    if not 0 < elapsed < 0.8 - 1e-6 or prior["choice"] != "approach_stop":
        return False
    paths = state["feasiblePaths"]
    old = prior["context"]
    if (
        any(old.get(k) != v for k, v in context.items() if k != "constraint")
        or any(
            context[k]
            for k in ("crossing", "clearing", "amber", "hazards", "occluded", "imminent", "close")
        )
        or context["signal"] not in ("red", "unknown")
        or set(paths) - {"yield", "approach_stop", "creep"}
        or "approach_stop" not in paths
        or abs(paths["approach_stop"]["targetMph"] - prior["target"]) >= 5
    ):
        return False
    line = state["road"]["plannedStopLineAheadM"]
    initial = prior.get("stopLine")
    speed = state["vehicle"]["wheelSpeedMps"]
    if (
        line is None
        or initial is None
        or line < minimum
        or speed < 1
        or not 0 < initial - line <= speed * elapsed + 4 * elapsed**2 + 0.3
        or abs(initial - line - speed * elapsed) > 4 * elapsed**2 + 0.3
        or gap is not None
        and gap < 2.7 + 1.25 * speed
        or ttc is not None
        and ttc <= 3
    ):
        return False
    if any(
        c["constraint"] != f"Stopping position is {max(0.0, d - 3.0):.1f} m ahead"
        for c, d in ((old, initial), (context, line))
    ):
        return False
    return not any(
        a["kind"] not in ("car", "truck", "bus")
        and abs(a["rightForwardM"][0]) < 5
        and -2 <= a["rightForwardM"][1] <= 32
        for a in state["nearbyRoadUsers"]
    )
