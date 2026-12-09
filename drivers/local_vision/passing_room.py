"""Check whether a short passing lane leaves room to get back before the next junction."""

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def timing():
    return json.loads(Path(__file__).with_name("passing-time.json").read_text())


def has_room(remaining, signal, cap, speed, width, gap, leader, length):
    # A long passing lane is not constrained by the next light on its own.
    # Work exclusively with onboard navigation and observed relative motion.
    if (
        remaining is None
        or signal is None
        or signal <= 0
        or remaining > signal + 55.0
        or remaining / max(3.0, cap) >= 24
        or gap is None
        or leader is None
    ):
        return True
    m = timing()
    # Room for entry, passing the rear bumper, and a full return into
    # a safe following interval ahead of the overtaken car.
    shift = m["interceptSeconds"] + m["widthOverSpeed"] * width / max(2.0, speed)
    limit = max(3.0, cap)
    distance = max(4.0, gap) + length + 2.7 + 1.2 * max(0.0, leader)
    pass_time = 2 * shift + distance / max(1.0, limit - max(0.0, leader))
    braking = max(25.0, 2.6 * limit + limit**2 / 6.4)
    return min(remaining, signal) - braking >= limit * pass_time


def can_finish_pass(remaining, signal, cap, speed, width, vision, actors):
    """Use the nearest reconstructed in-lane motor vehicle to budget the return."""
    gap = vision["frontGapM"]
    if gap is None:
        return True
    leader = min(
        (
            a
            for a in actors
            if a["relation"] == "ahead in lane"
            and a["ageS"] <= 0.21
            and a["kind"] in ("car", "truck", "bus")
            and a["footprint"]["center"][1] > 0
        ),
        key=lambda a: a["footprint"]["center"][1],
        default=None,
    )
    if not leader:
        return True
    shape = leader["footprint"]
    lead_gap = min(gap, max(0.0, shape["center"][1] - 0.5 * shape["lengthM"] - 2.33))
    speed_lead = (
        max(0.0, speed - vision["closingMps"])
        if vision["closingMps"] is not None
        else 0.0
    )
    if leader["forecast"] and shape["center"][1] < gap + 10:
        speed_lead = min(
            speed_lead, max(0.0, leader["forecast"][0][1] - leader["at"][1])
        )
    return has_room(
        remaining, signal, cap, speed, width, lead_gap, speed_lead, shape["lengthM"]
    )
