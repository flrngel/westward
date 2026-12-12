"""Transfer paired optional-pass time costs to D1 when only a crawl remains in lane.

The source pairs compare moving straight with changing lane. They identify the risk
of the destination lane, not the value of creeping. Check the new menu in a separate
camera drive before using the resulting checkpoint in a route trial.
"""

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from drivers.local_vision import pass_margin, through_interval
from drivers.local_vision.maneuver_features import WEIGHTS
from fit_native_pass_slots import read


def sample(rows):
    values = defaultdict(list)
    for _, _, _, action, lane, _, dt, seed in rows:
        if action == "change_right" and lane["endsNearSignal"]:
            values[seed].append(float(np.clip(dt, -40, 40)))
    return np.array([np.mean(v) for v in values.values()])


def error(a, fitted):
    return dict(
        n=len(a),
        priorMSE=float(np.mean(a**2)),
        fittedMSE=float(np.mean((a - fitted) ** 2)),
        meanSeconds=float(np.mean(a)),
    )


def run(data, parent, out):
    groups = read(data, parent)
    train = sample(groups["train"])
    if len(train) < 5:
        raise ValueError("Too few independent traffic seeds")
    # A ridge intercept with one observation per traffic seed. Shrink toward no update.
    folds = {reg: error(train, (train.sum() - train) / (len(train) - 1 + reg)) for reg in (1, 2, 4, 8, 16)}
    reg = min(folds, key=lambda r: folds[r]["fittedMSE"])
    fit = float(train.sum() / (len(train) + reg))
    scores = {"cv": folds[reg], **{k: error(sample(groups[k]), fit) for k in ("validation", "test")}}
    if not fit < 0 or any(not s["fittedMSE"] < s["priorMSE"] for s in scores.values()):
        raise ValueError(scores)
    # The same 5 seconds per log-odds unit and maximum correction as the original pass head.
    durations = [
        r[4]["travelSeconds"] for r in groups["train"] if r[3] == "change_right" and r[4]["endsNearSignal"]
    ]
    params = np.asarray([min(durations), max(durations), max(-1.8, fit / 5)])
    head = parent / WEIGHTS
    model = pass_margin.load(parent / pass_margin.FILE, head)
    timing = through_interval.load(parent)
    dest = out / "checkpoint"
    dest.mkdir(parents=True, exist_ok=False)
    for path in parent.glob("*.safetensors"):
        if path.name not in (pass_margin.FILE, through_interval.FILE):
            shutil.copy2(path, dest / path.name)
    save_file(
        dict(**model, taper=params),
        dest / pass_margin.FILE,
        metadata={"schema": pass_margin.SCHEMA, "base": hashlib.sha256(head.read_bytes()).hexdigest()},
    )
    if timing:
        save_file(
            {"setting": np.asarray(timing)},
            dest / through_interval.FILE,
            metadata={"schema": through_interval.SCHEMA, "base": through_interval.identity(dest)},
        )
    np.testing.assert_array_equal(
        pass_margin.load(dest / pass_margin.FILE, dest / WEIGHTS)["taper"], params
    )
    assert through_interval.load(dest) == timing
    report = dict(
        ridge=reg,
        folds=folds,
        scores=scores,
        parameters=params.tolist(),
        parent=through_interval.identity(parent),
        trainingSeeds=sorted(set(r[-1] for r in groups["train"])),
        targetMenuSupervised=False,
    )
    (out / "taper.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(scores, params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "parent", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
