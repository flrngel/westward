"""Train and verify a second, independent clearance test for limiting brake onset."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from fit_follow_window import train as forecast
from fit_moving_reserve import FLOW_TRAIN
from fit_visual_reserve import NATIVE, TEACHERS, parameters
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingClassifier

from drivers.local_vision import follow_window as model
from drivers.local_vision import through_interval as interval


def train(data, keys):
    b = np.vstack([data[k] for k in keys])
    x = np.asarray([model.reserve_features(row) for row in b[:, 5:]])
    return HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=12,
        l2_regularization=2.0,
        min_samples_leaf=25,
        early_stopping=False,
        random_state=667,
    ).fit(x, b[:, 4] >= x[:, model.WIDTH] + 2.0)


def evaluate(data, keys, tree, demand, restored=None):
    rows = []
    for k in keys:
        b = data[k]
        b = b[b[:, 1] > 0]
        if not len(b):
            continue
        x = b[:, 5:]
        a = demand.predict(x)
        features = np.asarray([model.reserve_features(row) for row in x])
        scores = tree.predict_proba(features)[:, 1]
        if restored:
            for source, expected in (("damped", a), ("reserve", scores)):
                actual = [
                    model.camera.raw_score(restored[source], row)
                    if source == "damped"
                    else model.camera.probability(restored[source], model.reserve_features(row))
                    for row in x
                ]
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        for row, expected, support in zip(b, a, scores, strict=True):
            fr, _, base, goal, safe = row[:5]
            state = row[5:]
            v, g, _, acc = state[:4]
            option = model.soften(state, expected, support)
            if not option:
                continue
            original = model.damped(state, expected)
            if original:
                base = original[1]
            if g > 2.7 + 0.65 * v + v * v / 9:
                base = max(base, min(-0.85, acc - 1.1))
            action = option[1]
            if action <= base:
                continue
            rows.append(
                [
                    k,
                    int(fr),
                    float(support),
                    float(safe - model.chassis.budget(v, action)),
                    float(abs(goal - base)),
                    float(abs(goal - action)),
                    float(action - base),
                ]
            )
    return rows


def grade(rows, minimum, sources):
    if not rows:
        return {"passed": False}
    _, margin, old, new, gain = np.asarray([r[2:] for r in rows]).T
    count = len({k[:-1] for k, *_ in rows})
    return {
        "passed": bool(
            len(rows) >= minimum
            and count >= sources
            and margin.min() >= 0.25
            and new.mean() < 0.8 * old.mean()
            and gain.max() <= 1.401
        ),
        "count": len(rows),
        "seeds": count,
        "minMarginM": float(margin.min()),
        "baseMAE": float(old.mean()),
        "candidateMAE": float(new.mean()),
        "deltaMps2": float(gain.sum()),
    }


def fit(cache, parent, out):
    out.mkdir(parents=True, exist_ok=False)
    keys = [*(str(k) + "n" for k in NATIVE), *(str(k) + "t" for k in TEACHERS)]
    data = {}
    for k in keys:
        b = np.load(cache / (k + ".npy"))
        if k[:-1] == "61583" or b.shape[1] != model.WIDTH + 5 or not np.isfinite(b).all():
            raise ValueError("Invalid observation")
        data[k] = b
    tr = sorted(set(FLOW_TRAIN) - {"481091n"})
    dev = sorted(set(keys) - set(tr))
    if {k[:-1] for k in tr} & {k[:-1] for k in dev}:
        raise ValueError("Traffic overlap")
    cv = []
    for seed in sorted({k[:-1] for k in tr}):
        keep = [k for k in tr if k[:-1] != seed]
        cv += evaluate(data, [k for k in tr if k[:-1] == seed], train(data, keep), forecast(data, keep))
    tree = train(data, tr)
    demand = forecast(data, tr)
    val = evaluate(data, dev, tree, demand)
    scores = [grade(cv, 40, 4), grade(val, 8, 3)]
    passed = all(s["passed"] for s in scores)
    report = {
        "passed": passed,
        "scores": scores,
        "training": tr,
        "development": dev,
        "omitted": cv,
        "offers": val,
    }
    print(scores, flush=True)
    if passed:
        previous = model.load(parent)
        if not isinstance(previous, dict) or set(previous) != {"damped"}:
            raise ValueError("Expected one base model")
        expected = parameters(demand)
        np.testing.assert_array_equal(previous["damped"][0], expected["nodes"])
        np.testing.assert_array_equal([previous["damped"][1]], expected["bias"])
        dest = out / "checkpoint"
        shutil.copytree(parent, dest)
        save_file(
            parameters(tree),
            dest / model.RESERVE_FILE,
            metadata={**model.camera.meta(dest / model.DAMPED_FILE), "schema": model.RESERVE_SCHEMA},
        )
        setting = interval.load(parent)
        if setting:
            save_file(
                {"setting": np.asarray(setting)},
                dest / interval.FILE,
                metadata={"schema": interval.SCHEMA, "base": interval.identity(dest)},
            )
            if interval.load(dest) != setting:
                raise ValueError("Changed intent calibration")
        evaluate(data, tr + dev, tree, demand, model.load(dest))
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "parent", "out"):
        parser.add_argument(arg, type=Path)
    fit(**vars(parser.parse_args()))
