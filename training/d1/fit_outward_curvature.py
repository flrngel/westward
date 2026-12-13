"""Calibrate the near-field steering correction on independent recorded motion."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_lane_curvature import TEACHERS, collect
from fit_queue_tracking import export

from drivers.local_vision import lane_curvature as lc
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.trajectory_tracking import requested_rack

SCALES = (None, 0.0, 0.125, 0.25, 0.375, 0.5)


def errors(rows, gain):
    results = []
    for _, lane, bus, arc in rows:
        v = bus["wheelSpeedMps"]
        if not 1 < v < 9:
            continue
        look = max(4.5, 4.2 + 0.52 * v)
        if arc[-1, 1] < look:
            continue
        target = requested_rack(arc[:, :2].tolist(), v)
        variants = [lc.regularize(lane, gain if scale is None else (*gain, scale), bus) for scale in SCALES]
        if variants[0] == variants[1]:
            continue
        values = []
        for path in variants:
            error = abs(requested_rack([p[:2] for p in path], v) - target)
            distances = [
                abs(x - np.interp(z, arc[:, 1], arc[:, 0])) for x, z, *_ in path[1:3] if z <= arc[-1, 1]
            ]
            if not distances:
                break
            if [p[1:] for p in path] != [p[1:] for p in lane]:
                raise ValueError("Changed lane geometry")
            values.append((error, np.mean(distances)))
        if len(values) == len(variants):
            results.append(values)
    return np.asarray(results)


def choose(data):
    # Equal weight per traffic seed, normalized by the parent's two errors.
    costs = []
    for r in data:
        means = r.mean(axis=0)
        costs.append((means / means[0]).mean(axis=1))
    return int(np.argmin(np.mean(costs, axis=0)))


def fit(root, parent, out):
    out.mkdir(parents=True, exist_ok=False)
    gain = lc.load(parent / lc.FILE, parent / WEIGHTS)
    if not gain or len(gain) != 3 or 61583 in TEACHERS:
        raise ValueError("Expected original curvature fit and independent traffic")
    rows = {k: errors(collect(root, k, with_vehicle=True), gain) for k in TEACHERS}
    index = choose([rows[k] for k in TEACHERS[:4]])
    results = {}
    for k, a in rows.items():
        j = choose([rows[s] for s in TEACHERS[:4] if s != k])
        old, new = a.mean(axis=0)[[0, j]]
        results[k] = {
            "count": len(a),
            "scale": SCALES[j],
            "original": old.tolist(),
            "updated": new.tolist(),
            "passed": bool(len(a) >= 15 and np.all(new < old)),
        }
        print(k, results[k], flush=True)
    passed = bool(index and all(r["passed"] for r in results.values()))
    if passed:
        export(parent, out, (*gain, SCALES[index]), module=lc, key="gain")
    report = {"passed": passed, "scale": SCALES[index], "scores": results}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "out"):
        p.add_argument(arg, type=Path)
    fit(**vars(p.parse_args()))
