"""Pair camera track histories with subsequent oriented boxes on independent training trips."""

import argparse
import gzip
import json
import math
import shutil
from pathlib import Path

import numpy as np
from fit_meeting_history import DEV, TRAIN, paired_tape, transform
from fit_parallel_clearance import margin, path_for
from fit_visual_reserve import parameters
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingRegressor

from drivers.local_vision import meeting_history
from drivers.local_vision import motion_context as m
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.oncoming import reference
from drivers.local_vision.trajectory_planner import forecast_intersection
from drivers.local_vision.visual_reserve import raw_score


def rows(root, seed, native, events):
    src, frames = paired_tape(root, seed, native)
    hist = {}
    with src.open() if native else gzip.open(src) as stream:
        for y in map(json.loads, stream):
            s = y["roadScene" if native else "scene"]
            f = y["observationFrame" if native else "frame"]
            o = y["observation"]
            v = o["vehicle"]
            actors = [{**a, "footprint": a.get("observedFootprint", a["footprint"])} for a in s["actors"]]
            hist = meeting_history.history(hist, actors, v, f)
            if f not in frames or f + 96 not in frames:
                continue
            lane = s["lane"]
            zone = bool(s["crosswalk"] or (s.get("junction") and abs(s["junction"]["distanceM"]) < 23))
            p = s["plans"][1]
            conflict = p.get("conflict")
            speed = v["wheelSpeedMps"]
            g = o["vision"]["frontGapM"]
            if (
                p["name"] == "proceed"
                and conflict
                and conflict["timeS"] >= 1.2
                and speed >= 2
                and p["targetMps"] >= 1.25
                and (g is None or g >= max(6, speed))
                and f + 180 in frames
                and s["stopPositionM"] is None
                and not (
                    p["targetLaneSide"]
                    or p.get("turnApexAheadM")
                    or s["occludedSides"]
                    or o["surround"]["cornerHazard"]
                )
            ):
                key = conflict["actor"]
                if any(a["id"] == key for a in actors):
                    events.append(
                        (
                            f,
                            margin(p, frames, f),
                            (conflict, actors, lane, {key: list(hist.get(key, ()))}, zone),
                            path_for(p),
                        )
                    )
            obs, cars = frames[f]
            bodies = {
                k: transform(car, obs)
                for k, car in cars.items()
                if car[1] in ("car", "truck", "bus", "van")
            }
            for a in actors:
                feat = m.encode(a, lane, hist.get(a["id"], []), zone, actors)
                if feat is None:
                    continue
                x, z, side = feat[:3]
                pairs = sorted(
                    (math.hypot(x - b[0], z - b[1]), k)
                    for k, b in bodies.items()
                    if abs(b[3] - feat[16]) < 0.85 and abs(b[4] - feat[17]) < 3.6
                )
                if (
                    not pairs
                    or pairs[0][0] > max(1.8, 0.09 * z)
                    or (len(pairs) > 1 and pairs[1][0] - pairs[0][0] < 0.85)
                ):
                    continue
                key = pairs[0][1]
                future = frames[f + 96][1].get(key)
                if not future:
                    continue
                w = transform(future, obs)
                ref = reference(lane, w[1])
                if not ref:
                    continue
                dy = w[0] - ref[0] - side
                dz = w[1] - z
                if abs(dy) > 32 or abs(dz) > 60:
                    continue
                yield [f, a["id"], dy, dz, m.wrap(math.degrees(w[2] - math.atan(ref[1]))), *feat]


def fit(a):
    arrays = {}
    for i in range(3):
        est = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=100,
            max_leaf_nodes=12,
            max_bins=128,
            learning_rate=0.12,
            min_samples_leaf=22,
            l2_regularization=0.01,
            early_stopping=False,
            random_state=134,
        ).fit(a[:, 5:], a[:, i + 2])

        z = parameters(est)
        arrays[str(i)] = z["nodes"]
        arrays[f"b{i}"] = z["bias"]
    return arrays


def run(root, parent, out):
    data = {}
    trials = {}
    training = [k for k, _ in TRAIN if k != 509033]
    for k, n in (*TRAIN, *DEV):
        if k in data or k == 61583:
            raise ValueError("Unexpected paired tape")
        trials[k] = []
        data[k] = np.asarray(list(rows(root, k, n, trials[k])), dtype=float)
        if not np.isfinite(data[k]).all() or data[k].shape[1] != 5 + m.WIDTH:
            raise ValueError("Bad camera features")
        print(k, len(data[k]), flush=True)
    out.mkdir(exist_ok=True, parents=True)

    def fit_model(skip=None):
        arrays = fit(np.vstack([data[k] for k in training if k != skip]))
        path = out / (f"omit-{skip}.safetensors" if skip else m.FILE)
        save_file(arrays, path, metadata=m.meta(parent / WEIGHTS))
        return m.load(path, parent / WEIGHTS)

    final = fit_model()
    results = {}
    scores = {}
    for k, records in data.items():
        models = fit_model(k) if k in training else final
        stats = []
        for v in records:
            x = v[5:]
            if not m.supported(x):
                continue
            target = v[2:5]
            prediction = [raw_score(e, x) for e in models]
            initial = [1.6 * x[9], 1.6 * x[8], x[4]]
            stats.append(np.abs(np.array([initial, prediction]) - target))
        scores[k] = stats
        changes = []
        for frame, distance, args, path in trials[k]:
            if m.verify(*args, models, path, forecast_intersection):
                changes.append([frame, distance])
        results[k] = changes
    groups = []
    for known in (True, False):
        obs = np.stack([v for k, items in scores.items() if (k in training) == known for v in items])
        groups.append({"count": len(obs), "meanAbsoluteError": obs.mean(axis=0).tolist()})
    revisions = [d for records in results.values() for _, d in records]
    ok = (
        len(revisions) >= 25
        and min(revisions) > 0.55
        and all(
            np.all(np.asarray(q["meanAbsoluteError"][1]) < np.asarray(q["meanAbsoluteError"][0]) * 0.8)
            for q in groups
        )
    )
    report = {
        "training": training,
        "count": sum(len(data[k]) for k in training),
        "cvAndDevelopment": groups,
        "changes": results,
        "minimumM": min(revisions, default=None),
        "total": len(revisions),
        "passed": ok,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(ok, len(revisions), report["minimumM"], groups, flush=True)
    if not ok:
        raise SystemExit(1)
    checkpoint = out / "checkpoint"
    checkpoint.mkdir()
    shutil.copy2(parent / WEIGHTS, checkpoint / WEIGHTS)
    shutil.copy2(out / m.FILE, checkpoint / m.FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
