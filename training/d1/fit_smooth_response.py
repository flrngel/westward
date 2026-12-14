"""Fit a continuous positive pedal response for a lead-constrained D1 through path."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_queue_tracking import export
from fit_reserve_response import collect, fit
from measure_corridor import TEACHERS
from scipy.optimize import minimize

from drivers.local_vision import reserve_response, trailing_response
from drivers.local_vision.trajectory_planner import DRIVE_ACCEL, pedal_acceleration


def learn(rows):
    # The target is acceleration over both the next wheel interval and the next 0.6 s.
    # Bound demand slope so that response does not decrease with a growing speed error.
    speed, measured, target, desired = np.asarray(
        [[r[k] for k in ("speed", "measured", "target", "desired")] for r in rows]
    ).T
    error = np.maximum(6.0, target) - speed
    imu = measured / DRIVE_ACCEL
    x = np.column_stack(
        [np.ones(len(rows)), imu, (speed - 7) / 7, (error - 2) / 2, np.clip(1 - imu, 0, 1) ** 2]
    )
    start = np.maximum(5.0, speed)
    floor = np.maximum(0.0, 1.2 * (5.0 - speed))
    blend = np.minimum(1.0, (target - start) / np.maximum(1e-12, 6.0 - start))

    def loss(weights):
        high = np.maximum(floor, error * np.clip(x @ weights, 0.8, 2.4))
        diff = np.minimum(DRIVE_ACCEL, floor + blend * (high - floor)) - desired
        return np.mean(np.sqrt(diff**2 + 0.05)) + 0.01 * ((weights[0] - 1.2) ** 2 + sum(weights[1:] ** 2))

    result = minimize(
        loss,
        [1, 0.3, 0, 0, 0],
        bounds=[(0.8, 1.6), (0, 1.6), (-0.65, 0.65), (-0.35, 0.35), (-0.65, 0.65)],
        method="Powell",
    )
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Cannot fit positive response")
    return tuple(map(float, result.x))


def original(r):
    delta = r["target"] - r["speed"]
    return min(DRIVE_ACCEL, 2.4 * delta) - 1.2 * delta > 0.08


def score(rows, prior, model):
    losses = []
    for r in rows:
        v, t, a = r["speed"], r["target"], r["measured"]
        gain = reserve_response.response_gain(prior, a) if original(r) else None
        new = trailing_response.smooth_gain(model, a, v, t)
        before = pedal_acceleration(v, t, reserve_gain=gain)
        after = pedal_acceleration(v, t, reserve_gain=new)
        if not (new is not None and 0 <= after <= pedal_acceleration(v, t) + 1.0e-9):
            raise ValueError("Unbounded accelerator response")
        losses.append([before - r["desired"], after - r["desired"]])
    e = np.asarray(losses)
    return {"n": len(e), "mae": np.mean(abs(e), axis=0).tolist(), "mse": np.mean(e**2, axis=0).tolist()}


def train(root, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = {k: list(collect(root, k, trailing=True, smooth=True)) for k in TEACHERS}
    (out / "rows.json").write_text(json.dumps(groups))
    scores = {}
    for k in TEACHERS:
        train_rows = [r for key in TEACHERS[:4] if key != k for r in groups[key]]
        prior = fit([r for r in train_rows if original(r)], inertial=True)
        weights = learn(train_rows)
        scores[k] = score(groups[k], prior, weights)
    passed = all(s["mae"][1] < s["mae"][0] and s["mse"][1] < s["mse"][0] for s in scores.values())
    if passed:
        export(parent, out, weights, module=trailing_response, key="gain")
    report = {
        "train": TEACHERS[:4],
        "held": TEACHERS[4:],
        "scores": scores,
        "weights": weights,
        "passed": passed,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(passed, weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "parent", "out"):
        p.add_argument(field, type=Path)
    train(**vars(p.parse_args()))
