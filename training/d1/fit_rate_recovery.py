"""Train a conservative change to the onset of a camera-driven brake command."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from fit_moving_reserve import FLOW_TRAIN
from fit_pacing_residual import paired_sweeps
from fit_visual_reserve import NATIVE, TEACHERS, parameters
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingClassifier

from drivers.local_vision import rate_recovery as model
from drivers.local_vision import through_interval as renew
from drivers.local_vision.cruise import following_speed_after_step, following_target
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.trajectory_planner import pedal_acceleration


def build(root, out):
    out.mkdir(exist_ok=True)
    for n, seeds in [(False, TEACHERS), (True, NATIVE)]:
        for k in seeds:
            name = str(k) + ("n" if n else "t")
            file = out / f"{name}.npy"
            if file.exists():
                raise FileExistsError(file)
            z = []
            for q, s, t in paired_sweeps(root, k, n, balanced=True):
                x = model.evidence(q, s)
                if x is None:
                    continue
                g = t["meters"]
                rate = max(
                    0.0, min((a - g) / dt for a, dt in zip(t["future"], (0.2, 0.4, 0.6, 1.0), strict=True))
                )
                z.append([t["frame"], g, rate, *x])
            np.save(file, np.asarray(z, dtype=float))
            print(name, len(z), flush=True)


def dataset(path):
    data = {}
    expected = {str(k) + "n" for k in NATIVE} | {str(k) + "t" for k in TEACHERS}
    if {a.stem for a in path.glob("*.npy")} != expected or any(k.startswith("61583") for k in expected):
        raise ValueError("Unregistered physical input")
    for a in sorted(path.glob("*.npy")):
        rows = []
        for row in np.load(a):
            frame, g, u = row[:3]
            x = row[3:]
            out = model.action(x)
            if not out:
                continue
            base, step, _, _ = out
            v = x[0]
            limit = following_speed_after_step(v, g, u, 0.2)
            goal = min(5 * (limit - v), pedal_acceleration(v, following_target(x[4], v, u, g)))
            unsafe = v + 0.2 * step > limit
            improvement = abs(goal - base) - abs(goal - step)
            rows.append([frame, base, step, goal, improvement, unsafe, *x])
        if rows:
            data[a.stem] = np.array(rows)
    return data


def fit(rows):
    x = rows[:, 6:]
    y = (rows[:, 4] > 0.05) & (rows[:, 5] == 0)
    w = np.where(rows[:, 5] > 0, 7.0, 1.0) * (0.25 + abs(rows[:, 4]))
    tree = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=8,
        l2_regularization=1.1,
        max_bins=64,
        min_samples_leaf=15,
        early_stopping=False,
        random_state=83,
    )
    return tree.fit(x, y, sample_weight=w)


def assess(tree, data, keys, restored=None):
    rows = np.vstack([data[k] for k in keys])
    pred = tree.predict_proba(rows[:, 6:])[:, 1]
    if restored is not None:
        np.testing.assert_allclose(
            [model.camera.probability(restored, r[6:]) for r in rows], pred, rtol=0, atol=1.0e-12
        )
    chosen = rows[pred >= 0.85]
    return {
        "rows": len(rows),
        "changed": len(chosen),
        "worse": int(sum(chosen[:, 4] < 0)),
        "shortfall": int(sum(chosen[:, 5])),
        "improvement": float(sum(chosen[:, 4])),
    }


def export(cache, parent, out):
    data = dataset(cache)
    train = sorted(FLOW_TRAIN)
    dev = sorted(set(data) - set(train))
    if {k[:-1] for k in train} & {k[:-1] for k in dev}:
        raise ValueError("Overlapping traffic")
    folds = {}
    for seed in sorted({k[:-1] for k in train}):
        tree = fit(np.vstack([data[k] for k in train if k[:-1] != seed]))
        folds[seed] = assess(tree, data, [k for k in train if k[:-1] == seed])
    tree = fit(np.vstack([data[k] for k in train]))
    val = assess(tree, data, dev)
    passed = bool(
        not val["shortfall"]
        and val["improvement"] > 0
        and sum(row["improvement"] for row in folds.values()) > 0
        and not any(row["shortfall"] for row in folds.values())
    )
    if passed:
        dest = out / "checkpoint"
        dest.mkdir()
        for file in parent.glob("*.safetensors"):
            if file.name == model.FILE:
                raise ValueError("Already fitted")
            if file.name != renew.FILE:
                shutil.copy2(file, dest / file.name)
        save_file(
            parameters(tree),
            dest / model.FILE,
            metadata={**model.camera.meta(dest / WEIGHTS), "schema": model.SCHEMA},
        )
        setting = renew.load(parent)
        if setting:
            save_file(
                {"setting": np.asarray(setting)},
                dest / renew.FILE,
                metadata={"schema": renew.SCHEMA, "base": renew.identity(dest)},
            )
            if renew.load(dest) != setting:
                raise ValueError("Different renewal policy")
        restored = model.load(dest, dest / WEIGHTS)
        assess(tree, data, train + dev, restored)
    report = {
        "train": train,
        "development": dev,
        "omittedTraffic": folds,
        "validation": val,
        "passed": passed,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(val, passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    build(args.root, args.out / "examples")
    export(args.out / "examples", args.parent, args.out)
