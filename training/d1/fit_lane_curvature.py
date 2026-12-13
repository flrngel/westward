"""Fit local centerline regularization to future onboard motion on independent traffic."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from fit_oblique_motion import paired_tape
from fit_queue_tracking import export
from measure_corridor import TEACHERS
from scipy.optimize import minimize_scalar

from drivers.local_vision import lane_curvature as lc
from drivers.local_vision.trajectory_tracking import requested_rack


def collect(root, seed, *, spatial=None, with_vehicle=False, include_straight=False):
    src, _ = paired_tape(root, seed, False)
    with gzip.open(src.parent / "teacher-motion.jsonl.gz") as fp:
        tape = {a["frame"]: a for a in map(json.loads, fp)}
    with gzip.open(src) as f:
        for r in map(json.loads, f):
            sc = r["scene"]
            p = sc["plans"][1]
            obs = r["observation"]
            v = obs["vehicle"]["wheelSpeedMps"]
            frame = r["frame"]
            if (
                not 1 < v < 18
                or "turnApexAheadM" in p
                or sc["laneOffsetFromItineraryM"]
                or sc["meetingOffsetM"]
                or sc["crosswalk"]
                or sc["occludedSides"]
                or p["indicator"] != "off"
                or r["changing"]
                or obs["surround"]["cornerHazard"]
                or any(a["name"].startswith(("change_", "ease_")) for a in sc["plans"])
            ):
                continue
            q = tape[frame]
            if r["pixels"] != q["pixels"] or r["seed"] != seed:
                raise ValueError("Unpaired instructor motion")
            arc = np.array([[0, 0, 0], *(q["arc"] or [])])
            if np.any(np.diff(arc[:, 1]) < 0):
                continue
            lane = sc["lane"]
            points = []
            if spatial is not None:
                ctrl = lc.regularize(lane, spatial)
                for i, kind, lead in lc.inertial_sections(lane, obs["vehicle"]):
                    x, z = ctrl[i][:2]
                    if z <= arc[-1, 1] and abs(lead - x) > 0.015:
                        points.append(
                            (
                                frame,
                                kind,
                                x,
                                lead - x,
                                float(np.interp(z, arc[:, 1], arc[:, 0])),
                                lane[i][0],
                            )
                        )
                if points:
                    yield (points, lane, obs["vehicle"], arc)
                continue
            for i, kind, residual in lc.sections(lane):
                x, z = lane[i][:2]
                if z <= arc[-1, 1]:
                    points.append((frame, kind, x, residual, float(np.interp(z, arc[:, 1], arc[:, 0]))))
            if points or include_straight:
                yield (points, lane, obs["vehicle"] if with_vehicle else v, arc)


def loss_matrix(rows):
    data = np.array([q for points, *_ in rows for q in points])
    _, idx, count = np.unique(data[:, 0], return_inverse=True, return_counts=True)
    return np.column_stack([data[:, 1:], 1 / count[idx]])


def loss(group, gains, rounded=True):
    kinds, x, d, y, w = group.T
    p = x + np.clip(d * np.asarray(gains)[kinds.astype(int)], -lc.LIMIT, lc.LIMIT)
    if rounded:
        p = np.round(p, 2)
    return float(np.average(abs(p - y), weights=w))


def fit(groups):
    def fit_one(k):
        terms = [g[g[:, 0] == k] for g in groups]
        # Average per exposure within seed, then across traffic seeds.
        fit = minimize_scalar(
            lambda w: np.mean([loss(g, [w] * 3, False) for g in terms]) + 0.02 * w * w,
            bounds=(0, 0.5),
            method="bounded",
        )
        if not fit.success or not np.isfinite(fit.fun):
            raise ValueError("Invalid fit")
        return float(fit.x)

    return tuple(map(fit_one, range(3)))


def steering(rows, gains):
    errors = []
    for _, lane, v, arc in rows:
        look = max(4.5, min(13.0, 4.2 + 0.52 * v))
        if arc[-1, 1] < look:
            continue
        target = requested_rack(arc[:, :2].tolist(), v)
        values = []
        for path in (lane, lc.regularize(lane, gains)):
            points = [[a, b] for a, b, *_ in path]
            values.append(abs(requested_rack(points, v) - target))
        errors.append(values)
    return np.mean(errors, axis=0).tolist()


def train(root, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = {k: list(collect(root, k)) for k in TEACHERS}
    train = {k: loss_matrix(rows[k]) for k in TEACHERS[:4]}
    gain = fit(list(train.values()))
    scores = {}
    for k, r in rows.items():
        setting = fit([t for key, t in train.items() if key != k]) if k in train else gain
        data = loss_matrix(r)
        scores[k] = {
            "gain": setting,
            "frames": len(r),
            "points": len(data),
            "before": loss(data, [0] * 3),
            "after": loss(data, setting),
            "rackMAEDeg": steering(r, setting),
        }
    passed = all(
        s["before"] > s["after"] and s["rackMAEDeg"][0] > s["rackMAEDeg"][1] for s in scores.values()
    )
    if passed:
        export(parent, out, gain, module=lc, key="gain")
    report = {"scores": scores, "gain": gain, "passed": passed}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))
