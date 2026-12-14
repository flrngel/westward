"""Compare two reachable pedal demands using swept clearance on independent camera tapes."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from fit_visual_reserve import NATIVE, TEACHERS, TRAIN, collect, parameters
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingClassifier

from drivers.local_vision import moving_reserve as model
from drivers.local_vision import visual_reserve as camera
from drivers.local_vision.cruise import following_speed_after_step, following_target
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.trajectory_planner import pedal_acceleration


def rows(root, k, n):
    for packet, scene, y, x in collect(root, k, n, moving=True):
        option = model.propose(packet, scene)
        if not option:
            continue
        a, choice, _, _, eligible = option
        z = y["meters"]
        v = y["speed"]
        # A changing owner on a fixed sweep still limits the yield distance.
        rate = max(0.0, min((d - z) / dt for d, dt in zip(y["future"], (0.2, 0.4, 0.6, 1.0), strict=True)))
        reserve = following_speed_after_step(v, z, rate, 0.2)
        target = following_target(y["cap"], v, rate, z)
        goal = min((reserve - v) * 5, pedal_acceleration(v, target))
        yield np.r_[y["frame"], v, reserve, a, goal, choice, eligible, model.features(packet, scene, x)]


FLOW_TRAIN = (*TRAIN, "503033n", "509033n", "439031n", "481091n", "363017n")


def fit(data, keys, flow=False):
    a = np.vstack([data[k] for k in keys])
    v, limit, base, goal, choice = a[:, 1:6].T
    y = (goal > (base + choice) * 0.5 + 0.1) & (limit >= v + 0.2 * choice)
    weight = np.where(limit < v + 0.2 * choice + 0.05, 4.0, 1.0)
    if flow:
        y = (goal > (base + choice) * 0.5 + 0.1) & (limit >= v + 0.2 * choice + 0.02)
        cost = np.abs(np.abs(goal - base) - np.abs(goal - choice))
        weight = np.where(limit < v + 0.2 * choice + 0.1, 6.0, 1.0) * (0.15 + cost**2)
    tree = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.13,
        max_leaf_nodes=9,
        l2_regularization=1.0,
        max_bins=96,
        min_samples_leaf=20,
        early_stopping=False,
        random_state=101,
    )
    return tree.fit(a[:, 7:], y, sample_weight=weight)


def assess(data, keys, tree, restored=None, *, flow=False):
    a = np.vstack([data[k] for k in keys])
    p = tree.predict_proba(a[:, 7:])[:, 1]
    if restored:
        np.testing.assert_allclose(
            [camera.probability(restored, row) for row in a[:, 7:]], p, atol=1.0e-12, rtol=0
        )
    v, limit, base, goal, choice, eligible = a[:, 1:7].T
    use = (p > 0.65) & (eligible > 0)
    if flow:
        gap, lead, cap = a[:, 8], np.maximum(0.0, a[:, 9]), v + a[:, -11]
        room = [model.flow_room(*row)[1] for row in zip(v, gap, lead, cap, choice, strict=True)]
        use = (p > model.FLOW_THRESHOLD) & room
    improvement = np.abs(goal - base) - np.abs(goal - choice)
    return {
        "rows": len(a),
        "proposals": int(use.sum()),
        "worse": int((use & (improvement < 0)).sum()),
        "exceedsReserve": int((use & (limit < v + 0.2 * choice)).sum()),
        "absoluteErrorReductionSum": round(float(improvement[use].sum()), 4),
    }


def train(cache, parent, out, *, flow=False):
    split = FLOW_TRAIN if flow else TRAIN
    data = {}
    for k, n in [(s, False) for s in TEACHERS] + [(s, True) for s in NATIVE]:
        key = f"{k}{'n' if n else 't'}"
        a = np.load(cache / (key + ".npz"))["r"]
        if a.shape[1] != model.WIDTH + 7 or not np.isfinite(a).all():
            raise ValueError("Invalid camera features")
        data[key] = a
    val = [k for k in data if k.endswith("t") and k not in split]
    test = [k for k in data if k.endswith("n") and k not in split]
    cv = {}
    for seed in sorted({k[:-1] for k in split}):
        omitted = [k for k in split if k[:-1] == seed]
        cv[seed] = assess(data, omitted, fit(data, [k for k in split if k not in omitted], flow), flow=flow)
    tree = fit(data, split, flow)
    weights = out / (model.FLOW_FILE if flow else model.FILE)
    save_file(
        parameters(tree),
        str(weights),
        metadata={**camera.meta(parent / WEIGHTS), "schema": model.FLOW_SCHEMA if flow else model.SCHEMA},
    )
    restored = model.load(out, parent / WEIGHTS)
    if flow:
        restored = restored["flow"]
    report = {
        name: assess(data, keys, tree, restored, flow=flow)
        for name, keys in [("train", split), ("development", val), ("native", test)]
    }
    ok = (
        all(
            not r["exceedsReserve"] and r["absoluteErrorReductionSum"] >= 0
            for r in [*cv.values(), *report.values()]
        )
        and sum(r["proposals"] for r in cv.values()) >= (180 if flow else 50)
        and report["native"]["proposals"] >= 25
        and report["native"]["absoluteErrorReductionSum"] > 0
    )
    report.update(cv=cv, passed=ok, trainTraffic=split, nativeTraffic=test, developmentTraffic=val)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    if ok:
        if len(list(parent.glob("*.safetensors"))) != 1:
            raise ValueError("Use the original maneuver head")
        dest = out / "checkpoint"
        dest.mkdir()
        for file in (parent / WEIGHTS, weights):
            shutil.copy2(file, dest / file.name)
        model.load(dest, dest / WEIGHTS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--flow", action="store_true")
    args = p.parse_args()
    cache = args.out / "examples"
    cache.mkdir(exist_ok=True, parents=True)
    for k, n in [(s, False) for s in TEACHERS] + [(s, True) for s in NATIVE]:
        key = f"{k}{'n' if n else 't'}"
        samples = list(rows(args.root, k, n))
        print(key, len(samples), flush=True)
        np.savez(cache / (key + ".npz"), r=samples)
    train(cache, args.parent, args.out, flow=args.flow)
