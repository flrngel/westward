import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
from fit_oblique_motion import (
    DEPTH_SECTIONS,
    SECTIONS,
    TEACHERS,
    paired_tape,
    transform,
)
from fit_queue_tracking import export
from label_body_motion import overlap

from drivers.local_vision import scale_motion as model
from drivers.local_vision.trajectory_planner import forecast_intersection


def collect(root, seed, native):
    src, frames = paired_tape(root, seed, native)
    traces = {}
    with src.open() if native else gzip.open(src) as f:
        for row in map(json.loads, f):
            fr = row["observationFrame" if native else "frame"]
            scene = row["roadScene" if native else "scene"]
            obs = row["observation"]
            traces = model.history(traces, fr / 60, obs["surround"]["tracks"], obs["vehicle"])
            if fr + 180 not in frames or fr not in frames:
                continue
            for a in scene["actors"]:
                b = a.get("observedFootprint", a["footprint"])
                a = {**a, "footprint": b}
                values = model.features(a, traces)
                if values is None:
                    continue
                origin, near = frames[fr]
                x, z = b["center"]
                matches = sorted(
                    (math.hypot(xx - x, zz - z), k)
                    for k, car in near.items()
                    if car[1] in ("car", "bus", "van", "truck")
                    for xx, zz in [transform(car, origin)[:2]]
                )
                k = (
                    matches[0][1]
                    if matches
                    and matches[0][0] < 2.2
                    and (len(matches) < 2 or matches[1][0] - matches[0][0] > 1)
                    else None
                )
                fut = [frames[fr + i * 12][1] for i in range(16)]
                bodies = [[transform(v, origin).tolist() for v in cars.values()] for cars in fut[1:]]
                target = (
                    [transform(z[k], origin).tolist() for z in fut]
                    if k and all(k in z for z in fut)
                    else None
                )
                plan = scene["plans"][1]
                yield {
                    "seed": seed,
                    "native": native,
                    "f": fr,
                    "values": values,
                    "actor": a,
                    "target": target,
                    "bodies": bodies,
                    "conflict": (plan["conflict"] or {}).get("actor") == a["id"],
                    "timed": plan["timed"],
                    "speed": obs["vehicle"]["wheelSpeedMps"],
                    "junction": bool(
                        scene["crosswalk"]
                        or (scene["junction"] and abs(scene["junction"]["distanceM"]) < 23)
                    ),
                    "history": traces[str(a["id"])],
                }


def learn(rows):
    # Mean squared one-second displacement error without the constant
    # localization error at the time of the first measurement.
    x = []
    y = []
    for r in rows:
        if not r["target"] or not model.supported(r["values"]):
            continue
        vx, vz, dx, dz = r["values"][:4]
        x.extend([dx, dz])
        y.extend(np.subtract(r["target"][5][:2], r["target"][0][:2]) - [vx, vz])
    return float(np.clip(np.dot(x, y) / np.dot(x, x), 0.0, 1.0))


def grade(rows, gain):
    error = []
    eligible = cleared = unsafe = 0
    for r in rows:
        values = r["values"]
        a = r["actor"]
        if not model.supported(values):
            continue
        if r["target"]:
            err = values[:2] - np.subtract(r["target"][5][:2], r["target"][0][:2])
            # Half a second of unchanged motion followed by the correction.
            error.append([np.linalg.norm(err), np.linalg.norm(err + gain * 0.5 * np.asarray(values[2:4]))])
        if not model.deployed(values, a) or r["speed"] < 2:
            continue
        eligible += 1
        if not r["conflict"]:
            continue
        t, x, z = np.asarray([[0.0, 0.0, 0.0], *r["timed"]]).T
        u = np.arange(16) * 0.2
        x = np.interp(u, t, x)
        z = np.interp(u, t, z)
        path = np.column_stack([u, x, z, np.arctan2(np.gradient(x), np.gradient(z))])[1:]
        c = forecast_intersection(path, [a])
        if not c or not model.verify(
            c, [a], {str(a["id"]): r["history"]}, gain, path, forecast_intersection
        ):
            continue
        cleared += 1
        unsafe += int(
            any(
                cars and overlap(np.tile(q[1:], (len(cars), 1)), np.asarray(cars), 0.2)
                for q, cars in zip(path, r["bodies"], strict=True)
            )
        )
    return {
        "matched": len(error),
        "mae": np.mean(error, axis=0).tolist() if error else None,
        "eligible": eligible,
        "cleared": cleared,
        "unsafe": unsafe,
    }


def fit(root, parent, out):
    out.mkdir(exist_ok=True, parents=True)
    data = {k: list(collect(root, k, False)) for k in TEACHERS}
    training = [r for k in TEACHERS[:4] for r in data[k]]
    gain = learn(training)
    omitted = {k: grade(data[k], learn([r for r in training if r["seed"] != k])) for k in TEACHERS[:4]}
    dev = grade([r for k in TEACHERS[4:] for r in data[k]], gain)
    replay = grade([r for k in (11003, *SECTIONS, *DEPTH_SECTIONS) for r in collect(root, k, True)], gain)
    passed = bool(
        gain
        and all(
            v["matched"] and v["mae"][1] < v["mae"][0] and not v["unsafe"]
            for v in [*omitted.values(), dev, replay]
        )
        and replay["cleared"] > 0
    )
    report = {"gain": gain, "omitted": omitted, "development": dev, "replay": replay, "passed": passed}
    print(report)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    if passed:
        export(parent, out, gain, module=model, key="gain")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Calibrate radial motion after a monocular template change.")
    for key in ("root", "parent", "out"):
        p.add_argument(key, type=Path)
    fit(**vars(p.parse_args()))
