"""Supervise the projected near side of approaching vehicles in the observed lane frame."""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
from fit_meeting_history import DEV, TRAIN, paired_tape, transform
from fit_parallel_clearance import margin, path_for

from drivers.local_vision import meeting_history
from drivers.local_vision import motion_context as m
from drivers.local_vision.oncoming import reference


def collect(root, seed, native, out):
    src, frames = paired_tape(root, seed, native)
    data = []
    hist = {}
    events = []
    with src.open() if native else gzip.open(src) as stream:
        for r in map(json.loads, stream):
            s = r["roadScene" if native else "scene"]
            f = r["observationFrame" if native else "frame"]
            obs = r["observation"]
            v = obs["vehicle"]
            speed = v["wheelSpeedMps"]
            actors = [{**a, "footprint": a.get("observedFootprint", a["footprint"])} for a in s["actors"]]
            hist = meeting_history.history(hist, actors, v, f)
            if f + 180 not in frames or f not in frames:
                continue
            lane = s["lane"]
            zone = bool(s["crosswalk"] or s.get("junction") and abs(s["junction"]["distanceM"]) < 23)
            p = s["plans"][1]
            c = p["conflict"]
            g = obs["vision"]["frontGapM"]
            origin, cars = frames[f]
            bodies = {
                k: transform(car, origin)
                for k, car in cars.items()
                if car[1] in ("car", "truck", "bus", "van")
            }
            for a in actors:
                x = m.encode(a, lane, hist.get(a["id"], ()), zone, actors)
                if not x or abs(x[2]) < 1.35 or abs(x[2]) > 9 or x[8] > -1.0 or x[1] < 5 or abs(x[4]) > 50:
                    continue
                if (
                    c
                    and c["actor"] == a["id"]
                    and p["name"] == "proceed"
                    and speed >= 2
                    and p["targetMps"] >= 1.25
                    and (g is None or g >= max(6, speed))
                    and not (
                        s["stopPositionM"] is not None
                        or p["targetLaneSide"]
                        or p.get("turnApexAheadM")
                        or s["occludedSides"]
                        or obs["surround"]["cornerHazard"]
                    )
                ):
                    events.append(
                        {
                            "frame": f,
                            "x": x,
                            "lane": lane,
                            "path": path_for(p),
                            "actors": actors,
                            "collision": c,
                            "gap": g,
                            "margin": margin(p, frames, f),
                            "action": s.get("selected"),
                            "cross": bool(s["crosswalk"]),
                        }
                    )
                pairs = sorted(
                    (math.hypot(x[0] - b[0], x[1] - b[1]), k)
                    for k, b in bodies.items()
                    if abs(x[16] - b[3]) < 0.85 and abs(x[17] - b[4]) < 3.6
                )
                if (
                    not pairs
                    or pairs[0][0] > max(1.8, 0.09 * x[1])
                    or len(pairs) > 1
                    and pairs[1][0] - pairs[0][0] < 0.85
                ):
                    continue
                key = pairs[0][1]
                sign = math.copysign(1, x[2])
                for j in (2, 4, 6, 8, 10, 12, 14, 15):
                    future = frames[f + 12 * j][1].get(key)
                    if not future:
                        continue
                    w = transform(future, origin)
                    ref = reference(lane, w[1])
                    if not ref:
                        continue
                    slope = math.atan(ref[1])
                    angle = w[2] - slope
                    side = (w[0] - ref[0]) * math.cos(slope) * sign
                    edge = side - (abs(math.sin(angle)) * w[4] + abs(math.cos(angle)) * w[3]) * 0.5
                    data.append(
                        [seed, f, edge, w[1] - x[1], m.wrap(math.degrees(angle)), side, j * 0.2, *x]
                    )
    if data:
        np.save(out / f"{seed}.npy", np.asarray(data))
    with gzip.open(out / f"{seed}.gz", "wt") as sink:
        for e in events:
            print(json.dumps(e), file=sink)
    print(seed, len(data), len(events), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for seed, n in [*TRAIN, *DEV]:
        collect(a.root, seed, n, a.out)
