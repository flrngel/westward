import json
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
from decision_dataset import rows

from drivers.local_vision.lane_depth import corridor, strips
from drivers.local_vision.memory_pressure import require_headroom
from drivers.local_vision.sensor_harness import camera_views


def ranges(center, ref):
    # Evaluator-only OBB tests with a short lengthwise segment at each station.
    ds = np.arange(0, 35, 0.45)
    z = ds + 2.33
    cx = center(z)
    slope = (center(z + 0.3) - center(z - 0.3)) / 0.6
    th = np.arctan(slope)
    co = np.cos(th)
    sn = np.sin(th)
    vs = np.zeros_like(cx, dtype=bool)
    persons = vs.copy()
    things = list(ref["actors"]) + [
        {
            "kind": "pedestrian",
            "center": f["person"],
            "axisDeg": 0,
            "widthM": 0.8,
            "lengthM": 1.8,
        }
        for f in ref["fallen"]
    ]
    for a in things:
        x, az = a["center"]
        ang = math.radians(a["axisDeg"])
        w = a["widthM"] * 0.5
        l = a["lengthM"] * 0.5
        if az + l + w < 1.6 or az - l - w > 39:
            continue
        dx = x - cx
        dz = az - z
        sc = np.abs(np.sin(ang - th))
        cc = np.abs(np.cos(ang - th))
        ok = (
            (np.abs(dx * co - dz * sn) <= 1.04 + w * cc + l * sc)
            & (np.abs(dx * sn + dz * co) <= 0.28 + l * cc + w * sc)
            & (
                np.abs(dx * math.cos(ang) - dz * math.sin(ang))
                <= w + 1.04 * cc + 0.28 * sc
            )
            & (
                np.abs(dx * math.sin(ang) + dz * math.cos(ang))
                <= l + 1.04 * sc + 0.28 * cc
            )
        )
        vs |= ok
        if a["kind"] in ("bike", "pedestrian"):
            persons |= ok

    def nearest(obj):
        return np.min(np.where(obj, ds[None, :], 34.0), axis=1)

    return nearest(vs), nearest(persons)


def save(out, name, i, arrays, meta):
    if not arrays:
        return
    np.save(out / f"{name}-{i}-rgb.npy", np.stack(arrays))
    np.save(out / f"{name}-{i}-labels.npy", np.stack(meta))
    arrays.clear()
    meta.clear()


def build(root, out):
    out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    for seed in (8421, 17389, 29443):
        for case, section in enumerate(
            json.loads((root / str(seed) / "sections.json").read_text())["segments"]
        ):
            p = root / section["directory"]
            name = f"{seed}-{case}"
            arrays = []
            meta = []
            i = 0

            with zipfile.ZipFile(p / "drive.inputs.zip") as archive:
                for r, t in zip(
                    rows(p / "drive.jsonl"),
                    rows(p / "episodes/evaluator-traffic.jsonl"),
                    strict=True,
                ):
                    frame = t["frame"]
                    assert frame == r["observationFrame"]
                    # Avoid repeating the same stopped traffic and capture distinct sections.
                    s = r["roadScene"]
                    bus = r["observation"]["vehicle"]
                    ego = bus["wheelSpeedMps"]
                    if frame % (120 if ego < 0.7 else 36):
                        continue
                    if frame % 600 == 0:
                        require_headroom()
                    sides = [0.0, -3.2, 3.2]
                    lane = s["lane"]
                    axis = corridor(lane, sides)
                    if axis is None:
                        continue
                    pixels = strips(camera_views(archive.read(f"{frame:07}.jpg")), axis)
                    g, person = ranges(axis, t)
                    x = axis(np.array([7.0, 15.0, 27.0, 34.0]))
                    # No station, seed, clock, traffic or world state enters the model.
                    for j in range(len(sides)):
                        arrays.append(pixels[j])
                        meta.append(
                            [
                                bus["pitchDeg"],
                                sides[j],
                                *x[j],
                                g[j],
                                person[j],
                                int(ego < 0.7),
                                frame,
                            ]
                        )
                    if len(arrays) >= 255:
                        save(out, name, i, arrays, meta)
                        i += 1
            save(out, name, i, arrays, meta)
            print("stored", name, i + 1, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.root, args.output)
