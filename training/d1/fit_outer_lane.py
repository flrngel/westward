"""Calibrate camera lane centers against independent future wheel motion."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fit_queue_tracking import export
from measure_corridor import TEACHERS, camera_source
from scipy.optimize import minimize_scalar

from drivers.local_vision import outer_lane


def collect(root, seed):
    if seed not in TEACHERS or seed == 61583:
        raise ValueError("Expected an independent teaching drive")
    path, labels = camera_source(root, seed, False)
    meta = json.loads((path.parent / "complete.json").read_text())
    check = json.loads((labels / f"{seed}.json").read_text())
    if check["seed"] != seed or check["source"] != meta["source"] or not check["complete"]:
        raise ValueError("Unverified teaching drive")
    with gzip.open(path) as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["cameraArchive"]["sha256"]:
            raise ValueError("Camera archive changed")
    with gzip.open(path.parent / "teacher-motion.jsonl.gz") as f:
        motion = {q["frame"]: q for q in map(json.loads, f)}
    with gzip.open(path) as f:
        for row in map(json.loads, f):
            scene = row["scene"]
            bias = scene["laneOffsetFromItineraryM"]
            if not bias or row["changing"]:
                continue
            frame = row["frame"]
            teacher = motion[frame]
            if row["seed"] != seed or row["pixels"] != teacher["pixels"]:
                raise ValueError("Unpaired wheel history")
            lane = scene["lane"]
            arc = np.array([[0, 0, 0], *(teacher["arc"] or [])])
            if (np.diff(arc[:, 1]) < 0).any():
                continue
            for i, anchor in outer_lane.anchors(lane, scene["map"]["boundaries"], bias):
                center, z = lane[i][:2]
                if 2 <= z <= arc[-1, 1]:
                    yield [frame, center, anchor, float(np.interp(z, arc[:, 1], arc[:, 0]))]


def error(group, gain, rounded=True):
    frames, old, anchor, target = group.T
    prediction = old + gain * (anchor - old)
    if rounded:
        prediction = np.round(prediction, 2)
    # A long strip of paint does not give this exposure additional votes.
    _, indices, counts = np.unique(frames, return_inverse=True, return_counts=True)
    return float(np.average(np.abs(prediction - target), weights=1 / counts[indices]))


def fit(groups):
    result = minimize_scalar(
        lambda w: np.mean([error(g, w, False) for g in groups]) + 0.025 * w * w,
        bounds=(0, 1),
        method="bounded",
    )
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Lane center fit failed")
    return float(result.x)


def train(root, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    data = {k: list(collect(root, k)) for k in TEACHERS}
    (out / "rows.json").write_text(json.dumps(data))
    train = {k: np.asarray(data[k]) for k in TEACHERS[:4]}
    gain = fit(list(train.values()))
    results = {}
    for seed in TEACHERS:
        g = fit([v for k, v in train.items() if k != seed]) if seed in train else gain
        a = np.asarray(data[seed])
        results[seed] = {
            "gain": g,
            "n": len(a),
            "frames": len(np.unique(a[:, 0])),
            "before": error(a, 0),
            "after": error(a, g),
        }
    passed = all(q["after"] < q["before"] for q in results.values())
    if passed:
        export(parent, out, gain, module=outer_lane, key="gain")
    report = {"gain": gain, "scores": results, "passed": passed}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))
