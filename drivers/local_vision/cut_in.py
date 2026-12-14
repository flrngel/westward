"""Estimate whether a closing vehicle's rear corner will enter the lane in the next second."""

import math

import numpy as np

from . import visual_reserve
from .cruise import following_target
from .oncoming import reference

FILE = "cut-in.safetensors"
SCHEMA = "westward-closing-corner-v1"


def load(path, parent):
    return visual_reserve.load(path / FILE, parent, schema=SCHEMA, width=17)


def features(v, a, lane, hist):
    if (
        not hist
        or not a["forecast"]
        or a["ageS"] > 0.05
        or a["kind"] not in ("car", "bus", "truck")
        or a.get("cycleAmbiguous")
    ):
        return
    b = a.get("observedFootprint") or a["footprint"]
    x, z = b["center"]
    vx, vz = [u - w for u, w in zip(a["forecast"][0], a["at"])]
    half = b["lengthM"] * 0.5
    wid = b["widthM"] * 0.5
    aft = z - half - 2.33
    if not 3 < v < 18 or not 1.6 < abs(x) < 4.6 or not 0 < aft < 19 or vz < 0.6 or v - vz < 1.5:
        return
    ref = reference(lane, z)
    back = reference(lane, z - half)
    if not ref or not back:
        return
    mid, slope = ref
    sign = 1 if x > 0 else -1
    yaw = math.radians(b["axisDeg"] or 0)
    axis = (yaw + math.pi / 2) % math.pi - math.pi / 2
    rear = sign * (x - half * math.sin(axis) - back[0]) - wid
    delta = sign * (x - mid) - wid
    pivot = sign * (a["at"][0] - back[0]) - wid
    lateral = sign * (vx - vz * slope)
    trace = []
    for t in hist[:-1]:
        dt = (hist[-1][0] - t[0]) / 60
        if 0.3 <= dt <= 1.1:
            undo = math.radians((hist[-1][7] + t[7]) * 0.5 * dt)
            trace.append(sign * (x - t[1] + t[2] * math.sin(undo)) / dt)
    drift = np.median(trace) if trace else lateral
    return np.asarray(
        [
            rear,
            delta,
            pivot,
            lateral,
            drift,
            sign * (axis - math.atan(slope)),
            sign * slope,
            half,
            wid,
            v,
            vz,
            aft,
            abs(x - a["at"][0]),
            b.get("cameraCount", 0),
            b.get("boxIoU", 0),
            len(hist),
            float(b["axisDeg"] is None),
        ]
    )


def action(v, u, g):
    if g > min(19.0, 2.7 + 1.4 * v + max(0.0, v - u) ** 2 / 5.0):
        return
    reserve = following_target(v + 0.3, v, u, g)
    return max(v - 2.5, min(v, reserve))


def predict(model, actors, lane, history, speed, cap):
    best = None
    for a in actors:
        x = features(speed, a, lane, history.get(a["id"], []))
        if x is None:
            continue
        ceiling = action(*x[9:12])
        if ceiling is None or ceiling >= cap:
            continue
        score = visual_reserve.probability(model, x)
        if score < 0.65:
            continue
        cap = float(ceiling)
        best = {"actor": a["id"], "score": score, "ceilingMps": cap}
    return best
