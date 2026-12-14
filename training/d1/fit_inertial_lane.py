"""Fit short wheel-path corrections using gyro and steering evidence on independent camera drives."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_lane_curvature import collect, loss_matrix
from fit_queue_tracking import export
from measure_corridor import TEACHERS
from scipy.optimize import minimize_scalar

from drivers.local_vision import lane_curvature as lc
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.trajectory_tracking import requested_rack


def error(data, gains, rounded=True):
    kind, x, u, y, origin, w = data.T
    p = origin + np.clip(x + u * np.asarray(gains)[kind.astype(int)] - origin, -lc.LIMIT, lc.LIMIT)
    if rounded:
        p = np.round(p, 2)
    return float(np.average(abs(p - y), weights=w))


def fit(data):
    def group(kind):
        batches = [b[b[:, 0] == kind] for b in data]
        fit = minimize_scalar(
            lambda g: np.mean([error(b, [g, g], False) for b in batches]) + 0.30 * g * g,
            bounds=(0, 0.35),
            method="bounded",
        )
        if not fit.success or not np.isfinite(fit.fun):
            raise ValueError("Invalid inertial fit")
        return float(fit.x)

    return tuple(map(group, range(2)))


def steering(rows, spatial, combined):
    errors = []
    for _, lane, bus, arc in rows:
        v = bus["wheelSpeedMps"]
        if arc[-1, 1] < max(4.5, min(13.0, 4.2 + 0.52 * v)):
            continue
        target = requested_rack(arc[:, :2].tolist(), v)
        values = []
        for gain in (spatial, combined):
            path = lc.regularize(lane, gain, bus)
            if any(
                abs(q[0] - p[0]) > lc.LIMIT + 1e-6 or q[1:] != p[1:]
                for p, q in zip(lane, path, strict=True)
            ):
                raise ValueError("Steering target exceeded its allowance")
            values.append(abs(requested_rack([q[:2] for q in path], v) - target))
        errors.append(values)
    return np.mean(errors, axis=0).tolist()


def train(root, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    spatial = lc.load(parent / lc.FILE, parent / WEIGHTS)
    if not spatial or len(spatial) != 3:
        raise ValueError("Expected spatial fit")
    rows = {s: list(collect(root, s, spatial=spatial)) for s in TEACHERS}
    groups = {s: loss_matrix(r) for s, r in rows.items()}
    gain = fit([groups[s] for s in TEACHERS[:4]])
    scores = {}
    for s, data in groups.items():
        w = fit([groups[k] for k in TEACHERS[:4] if k != s]) if s in TEACHERS[:4] else gain
        scores[s] = {
            "frames": len(rows[s]),
            "points": len(data),
            "gain": w,
            "before": error(data, [0, 0]),
            "after": error(data, w),
            "rackMAEDeg": steering(rows[s], spatial, spatial + w),
        }
    passed = all(
        q["before"] > q["after"] and q["rackMAEDeg"][0] > q["rackMAEDeg"][1] for q in scores.values()
    )
    if passed:
        export(parent, out, spatial + gain, module=lc, key="gain")
    report = {"passed": passed, "scores": scores, "gain": gain, "spatial": spatial}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        p.add_argument(name, type=Path)
    train(**vars(p.parse_args()))
