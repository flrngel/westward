"""Fit gyro-supported lane corrections against registered instructor motion."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_lane_curvature import TEACHERS, collect
from fit_queue_tracking import export

from drivers.local_vision import lane_curvature as lc
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.trajectory_tracking import requested_rack

GAINS = [(0.0, 0.0)] + [
    (u, v) for u in (0.10, 0.20, 0.30, 0.35) for v in (0.05, 0.15, 0.25, 0.35) if v <= u
]


def measure(rows, spatial):
    data = []
    for _, lane, bus, arc in rows:
        v = bus["wheelSpeedMps"]
        if arc[-1, 1] < max(4.5, min(13.0, 4.2 + 0.52 * v)):
            continue
        raw = lc.regularize(lane, spatial, bus)
        strongest = lc.regularize(lane, spatial + GAINS[-1], bus)
        if raw == strongest:
            continue
        indices = [
            i for i, (p, q) in enumerate(zip(raw, strongest, strict=True)) if p != q and p[1] <= arc[-1, 1]
        ]
        if not indices:
            continue
        target = requested_rack(arc[:, :2].tolist(), v)
        measured = np.interp([raw[i][1] for i in indices], arc[:, 1], arc[:, 0])
        errors = []
        for g in GAINS:
            path = lc.regularize(lane, spatial + g, bus)
            if any(
                p[1:] != q[1:] or abs(p[0] - q[0]) > lc.LIMIT + 1e-6
                for p, q in zip(path, lane, strict=True)
            ):
                raise ValueError("Changed boundary or exceeded movement limit")
            rack = requested_rack([p[:2] for p in path], v)
            errors.append(
                [
                    abs(rack - target),
                    np.mean(abs(measured - [path[i][0] for i in indices])),
                    abs(rack - bus["rackDeg"]),
                ]
            )
        data.append(errors)
    return np.asarray(data)


def learn(groups):
    # Equal traffic weights. The third term discourages rack reversals.
    scores = np.mean([g.mean(axis=0) / g[:, 0, :].mean(axis=0) for g in groups], axis=0)
    return int(np.argmin(scores @ np.array([0.45, 0.45, 0.1])))


def fit(root, parent, out):
    spatial = lc.load(parent / lc.FILE, parent / WEIGHTS)
    if len(spatial) != 4:
        raise ValueError("Expected outward calibration")
    groups = {s: measure(collect(root, s, with_vehicle=True), spatial) for s in TEACHERS}
    trained = learn([groups[s] for s in TEACHERS[:4]])
    report = {}
    for s, data in groups.items():
        k = learn([groups[z] for z in TEACHERS[:4] if z != s])
        before, after = data[:, [0, k]].mean(axis=0)
        report[s] = {
            "n": len(data),
            "gain": GAINS[k],
            "before": before.tolist(),
            "after": after.tolist(),
            "passed": len(data) > 15 and bool(np.all(after < before)),
        }
    passed = bool(trained) and all(q["passed"] for q in report.values())
    out.mkdir(exist_ok=True, parents=True)
    if passed:
        export(parent, out, spatial + GAINS[trained], module=lc, key="gain")
    result = {"passed": passed, "gain": GAINS[trained], "scores": report}
    (out / "report.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "out"):
        p.add_argument(arg, type=Path)
    fit(**vars(p.parse_args()))
