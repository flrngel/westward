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
    if choice not in CHOICES:
        raise ValueError("Unsupported intent duration or range")
    return choice


def eligible(setting, state, context, gap, ttc):
    horizon, headway, _ = setting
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
