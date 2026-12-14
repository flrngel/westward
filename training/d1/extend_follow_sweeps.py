"""Recover censored following labels by stitching later camera paths in the training frame."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from fit_follow_window import order
from fit_oblique_motion import paired_tape
from fit_pacing_residual import EXTRA_EVALUATION
from fit_visual_reserve import NATIVE, TEACHERS
from label_body_motion import transform
from measure_corridor import clearance, load_truth, sweep


def source(root, k, native):
    if k == 61583:
        raise ValueError("Reserved evaluation traffic")
    if not native or k not in EXTRA_EVALUATION:
        return paired_tape(root, k, native)
    path = (root / EXTRA_EVALUATION[k]).with_suffix(".jsonl")
    poses = root / "round604/truth"
    rc = json.loads((poses / f"{k}.json").read_text())
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if not rc["complete"] or rc["seed"] != k or rc["source"] != sha:
        raise ValueError("Incomplete supplemental traffic")
    return path, load_truth(poses / f"{k}.jsonl.gz")


def connect(path, view, origin, observer):
    # Express the later checked centerline in the first camera frame.
    ox, oz, yaw, *_ = transform([None, None, *observer, 0, 0], origin)
    c, s = math.cos(yaw), math.sin(yaw)
    q = np.asarray(view, dtype=float) @ np.array([[c, -s], [s, c]]) + [ox, oz]
    last = path[-1, 1]
    if len(q) < 3 or np.any(np.diff(q[:, 1]) <= 0) or q[0, 1] > last - 4 or q[-1, 1] < last + 3:
        return
    # Refuse non-overlapping viewpoints, forks and lateral shifts.
    stations = last + np.array([-4.0, -2.0, 0.0])
    err = np.interp(stations, path[:, 1], path[:, 0]) - np.interp(stations, q[:, 1], q[:, 0])
    if np.abs(err).max() > 0.6 or abs(err[-1] - err[0]) > 0.48:
        return
    extra = q[q[:, 1] > last + 2].copy()
    extra[:, 0] += err[-1] * np.maximum(0, 1 - (extra[:, 1] - last) / 10)
    return np.vstack((path, extra))


def measure(fr, paths, frames):
    if fr not in paths or fr not in frames or fr + 60 not in frames:
        return
    origin = frames[fr][0]
    path = np.asarray(paths[fr], dtype=float)
    if len(path) < 3 or path[-1, 1] < 29.9 or path[-1, 1] > 30.1:
        return
    for dt in (60, 120, 180):
        if fr + dt not in paths or fr + dt not in frames:
            break
        new = connect(path, paths[fr + dt], origin, frames[fr + dt][0])
        if new is None:
            break
        path = new
        if path[-1, 1] >= 60:
            break
    if path[-1, 1] < 33:
        return
    lane = sweep(path)
    if lane is None:
        return
    limit = float(min(60, lane[-1][-1] + lane[-2][-1]))
    obs = [clearance(lane, frames[fr + dt][1], origin, limit=limit) for dt in (0, 12, 24, 36, 60)]
    return limit, obs


def extend(root, cache, out):
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for native, seeds in ((False, TEACHERS), (True, NATIVE)):
        for k in seeds:
            src, frames = source(root, k, native)
            paths = {}
            instruments = {}
            with src.open() if native else gzip.open(src) as f:
                for r in map(json.loads, f):
                    plan = r["roadScene" if native else "scene"]["plans"][1]
                    frame = r["observationFrame" if native else "frame"]
                    q = r["observation"]
                    instruments[frame] = (
                        q["vehicle"]["wheelSpeedMps"],
                        q["vision"]["frontGapM"],
                        q["routeEstimate"]["curveSpeedMph"] * 0.44704,
                    )
                    if plan["targetLaneSide"] or plan["indicator"] != "off":
                        continue
                    paths[frame] = plan["path"]
            name = f"{k}{'n' if native else 't'}"
            dest = out / (name + ".npy")
            if dest.exists():
                raise FileExistsError(dest)
            base = np.load(cache / (name + ".npy"))
            capped = recovered = changed = 0
            with (out / (name + ".jsonl")).open("w") as stream:
                for a in base:
                    fr = int(a[0])
                    v, raw, cap = instruments[fr]
                    if not np.array_equal([v, raw, cap - v], a[[5, 6, 146]]):
                        raise ValueError(f"Wrong exposure for {name} at {fr}")
                    if fr not in paths:
                        continue
                    if v < 8.0:
                        continue
                    lane = sweep(paths[fr])
                    if lane is None:
                        continue
                    origin = frames[fr][0]
                    _, owner = clearance(lane, frames[fr + 60][1], origin)
                    if owner is not None:
                        continue
                    capped += 1
                    item = measure(fr, paths, frames)
                    if not item:
                        continue
                    bound, observations = item
                    distances = [round(z, 3) for z, _ in observations]

                    def label(ds, v=v, cap=cap):
                        return order({"speed": v, "cap": cap, "meters": ds[0], "future": ds[1:]})

                    before = label([min(30.0, z) for z in distances])
                    if not np.allclose(before, a[3:5], atol=0.001, rtol=0):
                        raise ValueError((k, fr, before, a[3:5]))
                    # New physical geometry is supervision only. Never increase the
                    # measured credit for the initial obstacle by assuming that
                    # successive *different* bodies are a single departing vehicle.
                    ids = {i for _, i in observations if i is not None}
                    if len(ids) > 1:
                        continue
                    cost, safe = label(distances)
                    recovered += 1
                    changed += int(abs(cost - a[3]) > 0.01)
                    stream.write(
                        json.dumps(
                            {
                                "frame": fr,
                                "limit": bound,
                                "distances": distances,
                                "old": a[3:5].tolist(),
                                "new": [cost, safe],
                            }
                        )
                        + "\n"
                    )
                    a[3:5] = cost, safe
            np.save(dest, base)
            report[name] = [capped, recovered, changed]
            print(name, report[name], flush=True)
            del frames
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "cache", "out"):
        p.add_argument(arg, type=Path)
    extend(**vars(p.parse_args()))
