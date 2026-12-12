"""Fit D1's optional closing-speed reserve on one second of measured corner motion."""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
from fit_meeting_history import collect
from fit_oblique_motion import DEPTH_SECTIONS, SECTIONS
from fit_visual_reserve import TEACHERS, TRAIN, parameters
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from drivers.local_vision import cut_in, visual_reserve
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.oncoming import reference


def minimum(lane, samples):
    clearance = []
    for x, z, yaw, width, length in samples:
        half = length * 0.5
        # Use the end facing the ego vehicle. A stopped car's estimated
        # direction can differ by a half turn between two adjacent views.
        angle = (yaw + math.pi / 2) % math.pi - math.pi / 2
        ref = reference(lane, z - half * math.cos(angle))
        if ref is None:
            return
        clearance.append(abs(x - half * math.sin(angle) - ref[0]) - abs(math.cos(angle)) * width * 0.5)
    return min(clearance)


def examples(root, k, n):
    for frame, t, x, lane, samples in collect(root, k, n, corner=cut_in.features):
        low = minimum(lane, samples)
        if low is not None:
            yield np.r_[frame, t, low, x]


def fit(data, keys):
    a = np.vstack([data[j] for j in keys])
    c = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.075,
        max_leaf_nodes=7,
        l2_regularization=1.0,
        max_bins=96,
        min_samples_leaf=16,
        early_stopping=False,
        random_state=103,
    )
    return c.fit(a[:, 3:], a[:, 2] < 1.4)


def assess(data, keys, tree, restored=None):
    a = np.vstack([data[j] for j in keys])
    x = a[:, 3:]
    p = tree.predict_proba(x)[:, 1]
    if restored:
        np.testing.assert_allclose(
            [visual_reserve.probability(restored, r) for r in x], p, atol=1.0e-12, rtol=0
        )
    return np.column_stack(
        [
            p,
            a[:, 2] < 1.4,
            -x[:, 0],
            np.array(
                [
                    (cap := cut_in.action(*r[9:12])) is not None and cap < t - 0.2
                    for r, t in zip(x, a[:, 1], strict=True)
                ]
            ),
        ]
    )


def grade(a):
    score, hit, dist, eligible = a.T
    applied = (score >= 0.65) & (eligible > 0)
    return {
        "rows": len(a),
        "staticAUC": round(float(roc_auc_score(hit, dist)), 4),
        "forecastAUC": round(float(roc_auc_score(hit, score)), 4),
        "limits": int(applied.sum()),
        "false": int((applied & (hit == 0)).sum()),
    }


def train(cache, parent, out):
    data = {}
    for k, n in [(s, False) for s in TEACHERS] + [(s, True) for s in [11003, *SECTIONS, *DEPTH_SECTIONS]]:
        name = f"{k}{'n' if n else 't'}"
        data[name] = np.load(cache / (name + ".npz"))["r"]
    cv = []
    for seed in sorted({j[:-1] for j in TRAIN}):
        omit = [j for j in TRAIN if j[:-1] == seed]
        cv.append(assess(data, omit, fit(data, [j for j in TRAIN if j not in omit])))
    tree = fit(data, TRAIN)
    weights = out / cut_in.FILE
    save_file(
        parameters(tree),
        str(weights),
        metadata={**visual_reserve.meta(parent / WEIGHTS), "schema": cut_in.SCHEMA},
    )
    restored = cut_in.load(out, parent / WEIGHTS)
    other = sorted(set(data) - set(TRAIN))
    result = {
        "cv": grade(np.vstack(cv)),
        "train": grade(assess(data, TRAIN, tree, restored)),
        "independent": grade(assess(data, other, tree, restored)),
    }
    result["passed"] = all(
        t["forecastAUC"] > t["staticAUC"] and t["limits"] >= 5 and t["false"] <= 0.25 * t["limits"]
        for t in result.values()
    )
    result.update(trainTraffic=TRAIN, independentTraffic=other)
    (out / "report.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)
    if result["passed"]:
        dest = out / "checkpoint"
        if (parent / "through-interval.safetensors").exists():
            raise ValueError("Use an unmodified intent interval")
        shutil.copytree(parent, dest)
        shutil.copy2(weights, dest / cut_in.FILE)
        cut_in.load(dest, dest / WEIGHTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parent", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cache = args.out / "examples"
    cache.mkdir(exist_ok=True, parents=True)
    for k, n in [(s, False) for s in TEACHERS] + [(s, True) for s in [11003, *SECTIONS, *DEPTH_SECTIONS]]:
        name = f"{k}{'n' if n else 't'}"
        a = list(examples(args.root, k, n))
        print(name, len(a), flush=True)
        np.savez(cache / (name + ".npz"), r=a)
    train(cache, args.parent, args.out)
