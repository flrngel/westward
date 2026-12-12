"""Use sustained adjacent motion to start checking a possible pass one exposure sooner."""

import hashlib
import math

from safetensors import safe_open

from .road_scene import path_axes

FILE = "opening-lane.safetensors"
SCHEMA = "westward-opening-lane-v1"


def meta(parent):
    return {"base": hashlib.sha256(parent.read_bytes()).hexdigest(), "schema": SCHEMA}


def load(path, parent):
    if not path.exists():
        return None
    with safe_open(path, framework="numpy") as fp:
        if fp.metadata() != meta(parent) or list(fp.keys()) != ["reserve"]:
            raise ValueError("Invalid passing motion parent")
        w = fp.get_tensor("reserve")
    if w.shape != (1,) or not 0 < w[0] < 10:
        raise ValueError("Invalid passing motion reserve")
    return float(w[0])


def measure(a, lane, v):
    b = a["footprint"]
    if (
        a["kind"] not in ("car", "bus", "truck")
        or a["ageS"]
        or a.get("cycleAmbiguous")
        or not a["forecast"]
        or b.get("axisDeg") is None
        or (b.get("boxIoU") or 0) < 0.65
        or (b.get("cameraCount") or 0) < 2
    ):
        return
    x, z = b["center"]
    vx, vz = (p - q for p, q in zip(a["forecast"][0], a["at"], strict=True))
    if not 8 < z <= 32 or not 2 < v <= 16 or vz < v + 1:
        return
    center = path_axes(lane, z)[0]
    slope = (path_axes(lane, z + 1)[0] - path_axes(lane, z - 1)[0]) * 0.5
    heading = abs((b["axisDeg"] - math.degrees(math.atan(slope)) + 90) % 180 - 90)
    if abs(slope) > 0.35 or not 2.2 < abs(x - center) < 4.7 or heading > 22 or abs(vx - slope * vz) > 1.7:
        return
    return float(vz - v), float(z), abs(float(vx - slope * vz))


def observe(actors, lane, speed, history, now):
    # One missing or repeated camera frame invalidates the motion series.
    frame = {}
    motion = {}
    for a in actors:
        values = measure(a, lane, speed)
        if values is None:
            continue
        rate, z, drift = values
        key = str(a["id"])
        frame[key] = z
        if drift > 1 or len(history) != 2 or not all(key in h for _, h in history):
            continue
        past, prev = history
        if abs(now - prev[0] - 0.2) > 1e-5 or abs(now - past[0] - 0.4) > 1e-5:
            continue
        v1 = (z - prev[1][key]) * 5
        v2 = (prev[1][key] - past[1][key]) * 5
        if min(v1, v2) < 0.5 or max(abs(v1 - rate), abs(v2 - rate)) > 3:
            continue
        motion[a["id"]] = min(rate, (v1 + v2) / 2)
    return history[-1:] + [[now, frame]], motion


def precheck(actor, motion, reserve, lane, shift, speed):
    """Only start a sweep. A car still inside the pace filter always blocks the actual vote."""
    if motion.get(actor["id"], 0) <= reserve + 2:
        return False
    b = actor["footprint"]
    x, z = b["center"]
    if abs(x - path_axes(lane, z)[0] - shift) > 1.15:
        return False
    back = z - 2.33 - 0.5 * math.hypot(b["lengthM"], b["widthM"])
    return back >= 2.7 + 0.55 * speed + speed**2 / 6.8
