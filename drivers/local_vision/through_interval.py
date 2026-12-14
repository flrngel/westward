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
    if (
        choice not in CHOICES
        and choice not in STOP_CHOICES
        and choice not in MENU_CHOICES
        and choice not in APPROACH_CHOICES
        and choice not in RELEASE_CHOICES
        and choice not in AMBER_STOP_CHOICES
    ):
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


# The first four values retain the through and stop-line calibration. Search
# speed, free space and lifetime on optional within-lane alternatives only.
MENU_CHOICES = [
    (3.5, 1.25, 12, 6, minimum, headway, ticks, menu)
    for minimum in (2, 4, 7)
    for headway in (0.9, 1.3)
    for ticks in (4, 6, 9)
    for menu in (0, 1, 2)
]


def same_through(prior, state, context, elapsed, setting, gap, ttc):
    """Retain an existing through vote only while the freshly checked path is available."""
    minimum, headway, ticks, menu = setting
    if prior.get("choice") != "proceed" or not 0 < elapsed < ticks / 5 - 1e-6:
        return False
    # A new legal pass, crossing, traffic light or hazard requires a new decision.
    old = prior["context"]
    if any(context[k] != old.get(k) for k in context if k != "paths"):
        return False
    if any(
        context[k]
        for k in ("hazards", "crossing", "clearing", "amber", "imminent", "close", "constraint", "occluded")
    ) or context["signal"] in ("amber", "red"):
        return False
    if context.get("nearSurface") == "weak":
        return False
    before, after = set(old["paths"]), set(context["paths"])
    if not {"yield", "proceed"} <= after or (before | after) - {"yield", "proceed", "keep_right", "creep"}:
        return False
    # Mode 0 permits removal only. Mode 1 admits keep_right, mode 2 also creep.
    if menu == 0 and after - before or menu == 1 and "creep" in after - before:
        return False
    road = state["road"]
    speed = state["vehicle"]["wheelSpeedMps"]
    target = state["feasiblePaths"]["proceed"]["targetMph"] * 0.44704
    line = road["stopLineAheadM"]
    if (
        speed < minimum
        or target < minimum
        or road["plannedStopLineAheadM"] is not None
        or (line is not None and line < max(18, 3 * speed))
        or (ttc is not None and ttc <= 2.5)
        or (gap is not None and gap < 2.7 + headway * speed)
    ):
        return False
    return not any(
        a["kind"] not in ("car", "truck", "bus")
        and abs(a["rightForwardM"][0]) < 5
        and -3 <= a["rightForwardM"][1] <= 35
        for a in state["nearbyRoadUsers"]
    )


# Continue tracking the same stop along the same physical lane. The latest
# controller still sees the queue, brake signals and freshly checked speed.
APPROACH_CHOICES = [
    (3.5, 1.25, 12, 6, 2, 0.9, 9, 2, ticks, minimum, headway)
    for ticks in (3, 4, 6, 8)
    for minimum in (3.5, 5.0, 8.0)
    for headway in (0.45, 0.8, 1.25)
]


def queue_stop(prior, state, context, elapsed, setting, gap, ttc, amber=()):
    ticks, minimum, headway = setting
    if prior.get("choice") != "approach_stop" or not 0 < elapsed < ticks / 5 - 1e-6:
        return False
    stopping_on_amber = context["signal"] == "amber"
    if stopping_on_amber:
        road = state["road"]
        # A changing distance to a still visible amber light does not
        # invalidate a D1 decision to stop. Never retain permission to go.
        if (
            not amber
            or prior.get("forced")
            or prior.get("intervention")
            or road.get("observedAspect") != "amber"
            or road.get("signalObservationAgeS") != 0
            or road["continueOnAmber"]
            or elapsed >= amber[0] / 5 - 1e-6
        ):
            return False
        minimum = max(minimum, amber[1])
        headway = max(headway, 1.0)
    old = prior["context"]
    if any(old.get(k) != v for k, v in context.items() if k not in ("constraint", "paths")):
        return False
    if any(
        context[k] for k in ("hazards", "amber", "crossing", "clearing", "occluded", "imminent")
    ) or context["signal"] not in ("red", "unknown", "amber"):
        return False
    paths = state["feasiblePaths"]
    if "approach_stop" not in paths or (set(old["paths"]) | set(paths)) - {
        "approach_stop",
        "creep",
        "yield",
    }:
        return False
    target = paths["approach_stop"]["targetMph"]
    speed = state["vehicle"]["wheelSpeedMps"]
    start = prior.get("stopLine")
    line = state["road"]["plannedStopLineAheadM"]
    if not (
        start
        and line
        and line >= minimum
        and speed > 0.1
        and target > 0.1
        and target <= prior["target"] + 3.0
    ):
        return False
    if (ttc is not None and ttc < 2.25) or (gap is not None and gap < 2.7 + headway * speed):
        return False
    if gap is not None and prior.get("gap") is not None and abs(gap - prior["gap"]) > 2 + speed * elapsed:
        return False
    if start < line or abs(start - line - speed * elapsed) > 4 * elapsed**2 + 0.3:
        return False
    if any(
        c["constraint"] != f"Stopping position is {max(0.0, d - 3.0):.1f} m ahead"
        for c, d in ((old, start), (context, line))
    ):
        return False
    return not any(
        a["kind"] not in ("car", "bus", "truck")
        and abs(a["rightForwardM"][0]) < 5
        and -2 <= a["rightForwardM"][1] <= 32
        for a in state["nearbyRoadUsers"]
    )


# An existing checked forward intent can outlive a disappearing hazard.
# A new hazard, path class, required stop or deteriorating gap always wins.
RELEASE_CHOICES = [
    (3.5, 1.25, 12, 6, 2, 0.9, 9, 2, 8, 3.5, 0.45, ticks, headway, mode)
    for ticks in (3, 4, 5, 6)
    for headway in (1.3, 1.0, 0.8)
    for mode in (0, 1)
]


def released_through(prior, state, context, elapsed, setting, gap, ttc):
    """Only reuse a D1 through vote if the complete current path is still offered."""
    ticks, headway, mode = setting
    if prior.get("choice") != "proceed" or prior.get("forced") or prior.get("intervention"):
        return False
    if not 0 < elapsed < ticks / 5 - 1e-6 or "proceed" not in state["feasiblePaths"]:
        return False
    old = prior["context"]
    if any(old.get(k) != v for k, v in context.items() if k not in ("paths", "hazards", "imminent")):
        return False
    if any(
        context[k]
        for k in ("close", "imminent", "occluded", "amber", "constraint", "crossing", "clearing", "hazards")
    ):
        return False
    if not mode and not (old["hazards"] or old["imminent"]):
        return False
    if context["signal"] in ("red", "amber") or context.get("nearSurface") == "weak":
        return False
    if (set(old["paths"]) | set(context["paths"])) - {"yield", "proceed", "creep", "keep_right", "follow"}:
        return False
    v = state["vehicle"]["wheelSpeedMps"]
    road = state["road"]
    line = road["stopLineAheadM"]
    if (
        v < 1.5
        or state["feasiblePaths"]["proceed"]["targetMph"] * 0.44704 < 1.5
        or road["plannedStopLineAheadM"] is not None
        or line is not None
        and 0 < line < max(12, 2 * v)
        or ttc is not None
        and ttc <= 2.5
        or gap is not None
        and gap < max(5, 2.7 + headway * v)
    ):
        return False
    return not any(
        a["kind"] not in ("car", "truck", "bus")
        and abs(a["rightForwardM"][0]) < 5
        and -3 <= a["rightForwardM"][1] <= 35
        for a in state["nearbyRoadUsers"]
    )


AMBER_STOP_CHOICES = [
    (3.5, 1.25, 12, 6, 2, 0.9, 9, 2, 8, 3.5, 0.45, 6, 0.8, 1, ticks, minimum)
    for ticks in (3, 4, 5, 6)
    for minimum in (18, 12, 8)
]
