"""Estimate steering preview from pose, wheel and yaw on independent instructor traffic."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_lane_curvature import TEACHERS, collect
from fit_queue_tracking import export
from scipy.optimize import minimize

from drivers.local_vision import lane_curvature as lc
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.trajectory_tracking import requested_rack


def measure(samples, parent):
    rows = []
    for _, lane, bus, arc in samples:
        v = bus["wheelSpeedMps"]
        look = max(4.5, min(13.0, 4.2 + 0.52 * v))
        if arc[-1, 1] < look:
            continue
        base = lc.regularize(lane, parent, bus)
        points = []
        for i, g, w, a in lc.preview_points(base, bus):
            x, z = base[i][:2]
            if z <= arc[-1, 1]:
                u = np.interp(z, arc[:, 1], arc[:, 0])
                points.append(
                    (i, [g * (1 - a), w * (1 - a), g * a, w * a], u, x, max(0.1, 1 - abs(z - look) / 4))
                )
        if points:
            rows.append((lane, bus, points, requested_rack(arc[:, :2].tolist(), v)))
    return rows


def train(groups):
    sizes = np.array([sum(len(row[2]) for row in data) for data in groups])
    weights = np.repeat(1 / sizes, sizes)
    _, x, y, prior, focus = zip(*(p for data in groups for row in data for p in row[2]), strict=True)
    x = np.array(x)
    y = np.subtract(y, prior)

    def loss(beta):
        err = x @ beta - y
        return np.sum(weights * focus * np.hypot(0.05, err)) + 0.001 * (beta @ beta)

    result = minimize(
        loss,
        np.zeros(4),
        method="SLSQP",
        bounds=[(0.0, 0.5)] * 4,
        constraints=[{"type": "ineq", "fun": lambda b: 0.65 - b.reshape(2, 2).sum(axis=1)}],
        tol=1.0e-10,
    )
    if not result.success:
        raise ValueError(result.message)
    return tuple(map(float, result.x))


def grade(rows, gain):
    errors = []
    for lane, bus, points, teacher in rows:
        path = lc.regularize(lane, gain, bus)
        if any(
            p[1:] != q[1:] or abs(p[0] - q[0]) > lc.LIMIT + 1.0e-6 for p, q in zip(path, lane, strict=True)
        ):
            raise ValueError("Movement limit or observed edges violated")
        rack = requested_rack([p[:2] for p in path], bus["wheelSpeedMps"])
        errors.append(
            [
                abs(teacher - rack),
                np.mean([abs(u - path[i][0]) for i, _, u, _, _ in points]),
                abs(rack - bus["rackDeg"]),
            ]
        )
    return np.mean(errors, axis=0)


def fit(root, parent, out):
    base = lc.load(parent / lc.FILE, parent / WEIGHTS)
    if len(base) != 4:
        raise ValueError("Expected a four-coefficient parent")
    groups = {
        s: measure(collect(root, s, with_vehicle=True, include_straight=True), base) for s in TEACHERS
    }
    report = {}
    for s, data in groups.items():
        beta = train([groups[t] for t in TEACHERS[:4] if t != s])
        before = grade(data, base)
        after = grade(data, base + beta)
        report[s] = {
            "n": len(data),
            "gain": beta,
            "before": before.tolist(),
            "after": after.tolist(),
            "passed": len(data) > 40 and bool(np.all(after < before)),
        }
        print(s, len(data), np.round(before, 4), np.round(after, 4), np.round(beta, 4))
    beta = train([groups[t] for t in TEACHERS[:4]])
    passed = all(q["passed"] for q in report.values())
    out.mkdir(exist_ok=True, parents=True)
    if passed:
        export(parent, out, base + beta, module=lc, key="gain")
    (out / "report.json").write_text(
        json.dumps({"passed": passed, "gain": beta, "scores": report}, indent=2)
    )
    print(passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "out"):
        p.add_argument(arg, type=Path)
    fit(**vars(p.parse_args()))
