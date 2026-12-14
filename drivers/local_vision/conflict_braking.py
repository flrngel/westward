"""Calibrate sustained braking behind uncertain, non-imminent camera conflicts."""

import math

from drivers.local_vision import visual_reserve as camera
from drivers.local_vision.cruise import following_speed_after_step
from drivers.local_vision.maneuver_features import WEIGHTS

FILE = "conflict-braking.safetensors"
SCHEMA = "westward-sustained-yield-v1"
WIDTH = 37
MINIMUM = 0.9


def load(path):
    return camera.load(path / FILE, path / WEIGHTS, schema=SCHEMA, width=WIDTH)


def curve(plan, speed, decel=1.1):
    from bisect import bisect_left

    path = plan["path"]
    seq = []
    d = 0.0
    for i in range(1, 7):
        v = max(0.0, speed - 0.2 * decel)
        d += 0.1 * (speed + v)
        speed = v
        j = max(1, bisect_left(path, d, key=lambda x: x[1]))
        if j >= len(path):
            return
        x0, y0 = path[j - 1]
        x1, y1 = path[j]
        if y1 <= y0:
            return
        seq.append((i * 0.2, x0 + (d - y0) * (x1 - x0) / (y1 - y0), d))
    return seq


def sample(packet, scene):
    p = scene["plans"][1]
    c = p.get("conflict")
    v = packet["vehicle"]
    speed = v["wheelSpeedMps"]
    if not (
        c
        and c["timeS"] >= 1.2
        and 2 < speed < 18
        and p["name"] == "proceed"
        and p["targetMps"] > 1.25
        and p["indicator"] == "off"
        and not p["targetLaneSide"]
        and "turnApexAheadM" not in p
    ):
        return
    a = next((a for a in scene["actors"] if a["id"] == c["actor"]), None)
    if not a or a["kind"] not in ("car", "truck", "bus") or a.get("cycleAmbiguous") or a["ageS"] > 0.21:
        return
    t, x, d = next(r for r in p["timed"] if r[0] >= c["timeS"])
    vis = packet["vision"]
    g = vis["frontGapM"]
    closing = vis["closingMps"]
    b = a.get("observedFootprint") or a["footprint"]
    ax, az = b["center"]
    vx, vz = [j - k for j, k in zip(a["forecast"][0], a["at"])] if a["forecast"] else (0.0, 0.0)
    side = min((abs(e["at"][0]) for e in scene["actors"] if abs(e["at"][1]) < 5), default=10.0)
    stop = min(d, g if g is not None else 90) - 0.2 * speed - 2.7
    available = stop - speed**2 / 12.8
    path = scene["plans"][0]
    q = curve(path, speed)
    if q is None:
        return
    allowed = (
        v["gear"] == "D"
        and scene["stopPositionM"] is None
        and not (
            scene["occludedSides"]
            or scene["crosswalk"]
            or scene["signal"]["continueOnAmber"]
            or scene["signal"]["aspect"] in ("red", "amber")
            or packet["surround"]["cornerHazard"]
            or vis["rearBrakeFaces"]
            or vis["trackedRearPanel"]
            or scene.get("inboundReserve")
            or scene.get("passingReserve")
            or "laneEndAheadM" in scene
        )
        and not any(
            e["kind"] not in ("car", "truck", "bus") and abs(e["at"][0]) < 6 and -4 < e["at"][1] < d + 7
            for e in scene["actors"]
        )
        and not (vis.get("timeToContactS") is not None and 0 <= vis["timeToContactS"] < 2.0)
        and az > 0
        and abs(x) <= 1.0
        and available >= 0
        and abs(q[-1][1]) < min(1.5, q[-1][2] * 0.12)
        and side > 2.2
        and (
            g is None
            or following_speed_after_step(speed, g, max(0, speed - (closing or 0)), 0.2) >= speed - 0.3
        )
    )
    slope = math.sin(math.radians(b["axisDeg"] or 0))
    j = scene.get("junction")
    z = [
        t,
        x,
        d,
        speed,
        available,
        p["targetMps"],
        p["targetMps"] - speed,
        g if g is not None else 90.0,
        closing or 0.0,
        float(g is None),
        ax,
        az,
        abs(ax),
        az - d,
        vx,
        vz,
        vz - speed,
        abs(vx),
        abs(slope),
        float(b["axisDeg"] is None),
        b["lengthM"],
        b["widthM"],
        b.get("cameraCount", 0),
        b.get("boxIoU", 0),
        a["confidence"],
        a["ageS"],
        float(bool(a.get("motionQuarterSeconds"))),
        float(bool(a.get("unimpededForecast"))),
        side,
        q[-1][1],
        v["longitudinalAccelMps2"],
        v["yawRateDegS"],
        v["rackDeg"],
        float(bool(j and abs(j["distanceM"]) < 23)),
        float(vis["rangeObserved"]),
        min(8.0, abs(az - speed * t)),
        abs(ax + vx * t - x),
    ]
    return z, allowed, q


def profile(model, packet, scene):
    e = sample(packet, scene)
    if e and e[1]:
        room = camera.raw_score(model, e[0])
        if room >= MINIMUM:
            return dict(clearanceM=round(room, 3), initialDecelMps2=1.1, forecastSeconds=1.2)
