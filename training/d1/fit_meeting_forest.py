"""Fit robust opposing traffic offsets and heading at the time of closest approach."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from fit_meeting_history import DEV, TRAIN, check, collect
from fit_visual_reserve import parameters
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingRegressor

from drivers.local_vision import meeting_history as model
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.visual_reserve import checked_model


def train(rows):
    x, y = map(np.asarray, zip(*[(model.encounter_features(u), lab) for u, lab, _ in rows if lab]))
    estimators = {}
    tensors = {}
    for index, key in enumerate(("offset", "axis")):
        tree = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_leaf_nodes=10,
            max_bins=80,
            learning_rate=0.10,
            max_iter=100,
            min_samples_leaf=18,
            l2_regularization=0.04,
            early_stopping=False,
            random_state=101,
        ).fit(x, y[:, index])
        values = parameters(tree)
        tensors[key] = values["nodes"]
        tensors[key + "Bias"] = values["bias"]
        estimators[key] = checked_model(values["nodes"], values["bias"], model.FOREST_WIDTH)
    return estimators, tensors


def fit(root, parent, out):
    rows = {}
    for k, n in (*TRAIN, *DEV):
        if k == 61583 or k in rows:
            raise ValueError("Non-independent traffic")
        rows[k] = list(collect(root, k, n))
        print(k, len(rows[k]), flush=True)

    def learn(skip=None):
        return train([r for k, _ in TRAIN if k != skip for r in rows[k]])

    out.mkdir(parents=True, exist_ok=True)
    _, tensors = learn()
    path = out / model.FILE
    head = parent / WEIGHTS
    save_file(tensors, path, metadata={**model.meta(head), "schema": model.FOREST_SCHEMA})
    beta = model.load(path, head)
    cv = {k: check(rows[k], learn(k)[0]) for k, _ in TRAIN}
    dev = {k: check(rows[k], beta) for k, _ in DEV}
    revised = [y for group in (cv, dev) for v in group.values() for _, y in v["revised"]]

    def aggregate(group):
        summary = [r for r in group.values() if r["exposures"]]
        return np.average(
            [r["mae"] for r in summary], axis=0, weights=[r["exposures"] for r in summary]
        ).tolist()

    scores = [aggregate(g) for g in (cv, dev)]
    ok = (
        len(revised) >= 50
        and min(revised) > 0.55
        and all(x1 < x0 and y1 < 0.6 * y0 for x0, x1, y0, y1 in scores)
    )
    report = {
        "passed": ok,
        "scores": scores,
        "training": sum(bool(lab) for k, _ in TRAIN for _, lab, _ in rows[k]),
        "revised": len(revised),
        "minimumM": min(revised, default=None),
        "cv": cv,
        "development": dev,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(ok, scores, len(revised), report["minimumM"], flush=True)
    if ok:
        dest = out / "checkpoint"
        dest.mkdir()
        for p in parent.glob("*.safetensors"):
            if p.name not in (WEIGHTS, "native-pass-margin.safetensors", "moving-flow.safetensors"):
                raise ValueError("Expected native pass and rolling head")
            shutil.copy2(p, dest / p.name)
        shutil.copy2(path, dest / path.name)
        model.load(dest / path.name, dest / WEIGHTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "out"):
        ap.add_argument(arg, type=Path)
    fit(**vars(ap.parse_args()))
