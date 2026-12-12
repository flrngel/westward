"""Fit sustained accelerator feedback with two independent front-camera measurements."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from fit_queue_tracking import export
from fit_reserve_response import collect
from fit_smooth_response import learn
from measure_corridor import TEACHERS, camera_source

from drivers.local_vision import trailing_response as response
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.trajectory_planner import pedal_acceleration


def samples(root, seed):
    if seed not in TEACHERS or seed == 61583:
        raise ValueError("Expected an independent instructor")
    rows = {r["frame"]: r for r in collect(root, seed, trailing=True, smooth=True)}
    path, _ = camera_source(root, seed, False)
    with gzip.open(path.parent / "teacher-motion.jsonl.gz") as f:
        future = {r["frame"]: r for r in map(json.loads, f)}
    with gzip.open(path) as f:
        for event in map(json.loads, f):
            frame = event["frame"]
            if frame not in rows:
                continue
            r = rows.pop(frame)
            q = future[frame]
            if q["pixels"] != event["pixels"] or len(q["arc"]) < 5:
                raise ValueError("Need one second of paired motion")
            speeds = [row[2] for row in q["arc"]]
            now, late = np.clip([(speeds[0] - r["speed"]) / 0.2, speeds[4] - r["speed"]], 0, 3.55)
            vision = event["observation"]["vision"]
            yield {
                **r,
                "vision": {k: vision[k] for k in ("mainLead", "wideLead", "frontGapM")},
                "early": now,
                "late": late,
            }
    if rows:
        raise ValueError("Missing camera observations")


def design(rows, prior):
    def action(r, w):
        v, t = r["speed"], r["target"]
        gain = response.smooth_gain(w, r["measured"], v, t, r["vision"])
        return pedal_acceleration(v, t, reserve_gain=gain)

    return np.array(
        [[action(r, prior), action(r, (*prior, 1.0)), r["desired"], r["early"], r["late"]] for r in rows]
    ).T


def fit(rows, prior):
    current, upper, mid, now, late = design(rows, prior)
    capacity = upper - current
    # Half the weight on demand sustained through 600 ms, a quarter
    # each on the next wheel packet and the one-second moving average.
    error = 0.5 * mid + 0.25 * (now + late) - current
    return float(np.clip((capacity @ error) / (capacity @ capacity + 1), 0, 1))


def evaluate(rows, prior, coefficient):
    current, upper, *goals = design(rows, prior)
    prediction = design(rows, (*prior, coefficient))[0]
    if np.any(prediction < current - 1e-8) or np.any(prediction > upper + 1e-8):
        raise ValueError("Feedback exceeds available acceleration")
    np.testing.assert_allclose(prediction, current + coefficient * (upper - current), atol=1e-9)
    delta = (prediction - goals) ** 2 - (current - goals) ** 2
    return {
        "n": len(rows),
        "changed": int(sum(prediction > current + 1e-5)),
        "mseDelta": delta.mean(axis=1).tolist(),
        "weighted": float(np.average(delta.mean(axis=1), weights=[2, 1, 1])),
        "coefficient": coefficient,
    }


def train(root, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = {s: list(samples(root, s)) for s in TEACHERS}
    scores = {}
    for s in TEACHERS:
        rows = [r for k in TEACHERS[:4] if k != s for r in groups[k]]
        prior = learn(rows)
        coefficient = fit(rows, prior)
        scores[s] = evaluate(groups[s], prior, coefficient)
    old = response.load(parent / response.FILE, parent / WEIGHTS)
    np.testing.assert_allclose(prior, old, rtol=1.0e-6)
    passed = sum(scores[s]["weighted"] for s in TEACHERS[:4]) < 0 and all(
        scores[s]["weighted"] < 0 for s in TEACHERS[4:]
    )
    (out / "report.json").write_text(
        json.dumps(
            {"training": TEACHERS[:4], "held": TEACHERS[4:], "scores": scores, "passed": passed},
            indent=2,
            allow_nan=False,
        )
    )
    if not passed:
        raise ValueError("Feedback failed transfer")
    export(parent, out, (*prior, coefficient), module=response, key="gain")
    print(coefficient, {k: round(v["weighted"], 5) for k, v in scores.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))
