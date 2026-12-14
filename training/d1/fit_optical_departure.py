"""Predict motion out of a standstill and calibrate errors on independent physical films."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS, paired_tape
from fit_queue_tracking import export
from measure_corridor import SECTIONS, TEACHERS, clearance, sweep

from drivers.local_vision import optical_departure as model


def collect(root, k, native):
    source, truth = paired_tape(root, k, native)
    history = []
    with source.open() if native else gzip.open(source) as f:
        for r in map(json.loads, f):
            frame = r["observationFrame" if native else "frame"]
            s = r["roadScene" if native else "scene"]
            obs = r["observation"]
            history, data = model.observe(frame / 60, obs, s, history)
            if data is None or frame not in truth or frame + 60 not in truth:
                continue
            arc = sweep(s["plans"][1]["path"])
            if arc is None:
                continue
            origin, actors = truth[frame]
            d, owner = clearance(arc, actors, origin)
            later = [clearance(arc, truth[frame + j][1], origin)[0] for j in (12, 24, 36, 60)]
            speed = min((z - d) / t for z, t in zip(later, (0.2, 0.4, 0.6, 1.0), strict=True))
            yield (data, obs, frame, d, speed, owner is not None)


def fit(rows):
    x = np.asarray([r[0][0] for r in rows])
    y = np.clip([r[4] for r in rows], -0.25, 3)
    return tuple(np.linalg.solve(x.T @ x + 2 * np.eye(x.shape[1]), x.T @ y).tolist())


def grade(rows, w):
    mae = []
    hits = []
    failures = 0
    for data, obs, frame, d, actual, found in rows:
        x = data[0]
        y = np.clip(actual, -0.25, 3)
        mae.append((abs(x[4] - y), abs(x @ w[:-2] - y)))
        offer = model.limit(data, obs, w)
        if offer:
            hits.append(frame)
            if not found or actual < offer or d < 2.7 + 0.65 * offer + offer**2 / 7.6:
                failures += 1
    return {
        "observations": len(rows),
        "error": np.mean(mae, axis=0).tolist() if mae else None,
        "offers": hits,
        "unsafe": failures,
    }


def run(root, parent, out):
    out.mkdir(exist_ok=True, parents=True)
    groups = {
        str(k) + ("n" if n else "t"): list(collect(root, k, n))
        for k, n in [
            *((k, False) for k in TEACHERS),
            *((k, True) for k in (11003, *SECTIONS, *DEPTH_SECTIONS)),
        ]
    }
    train = [str(k) + "t" for k in TEACHERS[:4]]

    def learned(except_seed=None):
        return fit([r for k in train if k != except_seed for r in groups[k]])

    cv = {k: learned(k) for k in train}
    error = max(float(r[0][0] @ cv[k]) - r[4] for k in train for r in groups[k])
    range_error = max(r[1]["vision"]["frontGapM"] - r[3] for k in train for r in groups[k])
    weights = (*learned(), max(0.25, error), max(0.25, range_error))
    scores = {k: grade(v, (*cv.get(k, weights[:-2]), *weights[-2:])) for k, v in groups.items()}
    good = (
        all(q["error"][0] > q["error"][1] for q in scores.values() if q["observations"] >= 4)
        and sum(len(q["offers"]) for k, q in scores.items() if k.endswith("n")) >= 5
        and not any(q["unsafe"] for q in scores.values())
        and 0 < error < 2
    )
    report = {
        "passed": good,
        "train": train,
        "reserve": weights[-2],
        "rangeReserveM": weights[-1],
        "scores": scores,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)
    if good:
        export(parent, out, weights, module=model, key="weights")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
