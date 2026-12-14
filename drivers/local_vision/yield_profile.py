"""Calibrate the first braking interval of a yield against future swept clearance."""

import math

from . import visual_reserve
from .maneuver_features import WEIGHTS

FILE = "yield-profile.safetensors"
SCHEMA = "westward-yield-profile-v1"
WIDTH = 33


def load(parent):
    return visual_reserve.load(parent / FILE, parent / WEIGHTS, schema=SCHEMA, width=WIDTH)


def features(primary, actors, speed, gap, closing):
    c = primary.get("conflict")
    if (
        not c
        or c["timeS"] < 1.2
        or not 2 < speed < 19
        or primary["name"] != "proceed"
        or primary["targetMps"] < 1.25
        or primary["targetLaneSide"]
        or primary["indicator"] != "off"
        or primary.get("turnApexAheadM") is not None
    ):
        return
    if gap is not None and closing and closing > 0 and gap / closing <= 3:
        return
    a = next((a for a in actors if a["id"] == c["actor"]), None)
    if not a or a["kind"] not in ("car", "truck", "bus") or a.get("cycleAmbiguous") or a["ageS"] > 0.21:
        return
    t, x, d = next(r for r in primary["timed"] if r[0] >= c["timeS"])
    if any(
        e["kind"] not in ("car", "truck", "bus") and abs(e["at"][0]) < 6 and -4 < e["at"][1] < d + 7
        for e in actors
    ):
        return
    # Budget one full exposure even at the old speed and retain 2.7 m
    # before either the measured leader or the first predicted overlap.
    room = min(d, gap if gap is not None else 100.0) - 0.2 * speed - 2.7
    if room <= 0 or speed**2 > 2 * 5.2 * room:
        return
    b = a["footprint"]
    ax, az = b["center"]
    vx, vz = [z - w for z, w in zip(a["forecast"][0], a["at"])] if a["forecast"] else (0.0, 0.0)
    axis = math.radians(b["axisDeg"] or 0)
    return [
        t,
        x,
        d,
        speed,
        room,
        primary["targetMps"],
        primary["targetMps"] - speed,
        gap if gap is not None else 90.0,
        closing or 0.0,
        float(gap is None),
        float(closing is None),
        ax,
        az,
        abs(ax),
        az - d,
        vx,
        vz,
        vz - speed,
        abs(vx),
        abs(math.sin(axis)),
        float(b["axisDeg"] is None),
        b["lengthM"],
        b["widthM"],
        b.get("cameraCount", 0),
        b.get("boxIoU", 0),
        a["confidence"],
        a["ageS"],
        float(bool(a.get("motionQuarterSeconds"))),
        float(bool(a.get("unimpededForecast"))),
        float("front-main" in a["views"]),
        float("front-wide" in a["views"]),
        float("front-narrow" in a["views"]),
        float(az < 0),
    ]


def supported(row, actors):
    return (
        row[12] > 0
        and abs(row[1]) < min(1.1, 0.1 * row[2])
        and not any(abs(a["at"][0]) < 2.8 and abs(a["at"][1]) < 5 for a in actors)
    )


def profile(model, packet, scene):
    v = packet["vehicle"]
    vis = packet["vision"]
    junction = scene.get("junction")
    if (
        v["brake"] > 0.01
        or v["longitudinalAccelMps2"] < -0.8
        or scene["signal"]["continueOnAmber"]
        or v["gear"] != "D"
        or scene["stopPositionM"] is not None
        or scene["occludedSides"]
        or scene["crosswalk"]
        or (junction and abs(junction["distanceM"]) < 23)
        or scene["signal"]["aspect"] in ("red", "amber")
        or packet["surround"]["cornerHazard"]
        or vis["rearBrakeFaces"]
        or vis["trackedRearPanel"]
        or scene.get("inboundReserve")
    ):
        return
    row = features(
        scene["plans"][1], scene["actors"], v["wheelSpeedMps"], vis["frontGapM"], vis["closingMps"]
    )
    if row and supported(row, scene["actors"]) and stopping_curve(scene["plans"][1], v["wheelSpeedMps"]):
        clearance = visual_reserve.raw_score(model, row)
        if clearance >= 0.7:
            return {
                "clearanceM": round(float(clearance), 3),
                "initialDecelMps2": round(max(1.1, 2.0 - (float(clearance) - 0.7)), 3),
            }


def stopping_curve(primary, speed, soft=True):
    """Project one second of service braking with an optional lighter first exposure."""
    from bisect import bisect_left

    line = primary["path"]
    curve = []
    d = 0.0
    for step in range(1, 6):
        brake = (1.1 if step == 1 else 3.2) if soft else 3.2
        nxt = max(0.0, speed - 0.2 * brake)
        d += 0.1 * (speed + nxt)
        speed = nxt
        j = max(1, bisect_left(line, d, key=lambda q: q[1]))
        if j >= len(line):
            return
        x0, z0 = line[j - 1]
        x1, z1 = line[j]
        x = x0 + (d - z0) * (x1 - x0) / max(0.001, z1 - z0)
        curve.append((step * 0.2, x, d))
    return curve
