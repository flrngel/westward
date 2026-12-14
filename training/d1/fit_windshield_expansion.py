"""Fit and calibrate a lower bound on motor-vehicle travel using two forward silhouettes."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from drivers.local_vision.oncoming import estimate


def load(src, s):
    with np.load(src / f"{s}.npz", allow_pickle=False) as d:
        x, y, loc, ids = d["X"], d["Y"], d["loc"], d["ids"]
    return x, y[:, :3].min(axis=1), loc, ids


def forest(m):
    return {
        "bias": float(m._baseline_prediction[0, 0]),
        "trees": [
            [
                [
                    int(q["feature_idx"]),
                    float(q["num_threshold"]),
                    int(q["left"]),
                    int(q["right"]),
                ]
                if not q["is_leaf"]
                else [float(q["value"])]
                for q in tree[0].nodes
            ]
            for tree in m._predictors
        ],
    }


def permitted(x):
    # This applies only to a distant, well-observed vehicle with braking room even
    # if it stopped at the original estimated position. Do not move a close blockage.
    v = x[:, 0]
    return (
        (v >= 3)
        & (x[:, 2] > 2.7 + 0.8 * v + v * v / 8.5 + 4)
        & (x[:, 2] < 62)
        & (np.abs(x[:, 3]) < 2.6)
        & (x[:, 4] < 20)
        & (abs(x[:, 5]) < 2.0)
        & (x[:, 6] < 5)
        & (x[:, 9] >= 0.79)
        & (x[:, 16] < 0.21)
        & (x[:, 31] < 0.3)
    )


def grade(q, values, margin):
    x, y, loc, ids = q
    orig = x[:, 1]
    allow = permitted(x)
    new = np.where(
        allow,
        np.maximum(orig, np.minimum.reduce([values - margin, x[:, 0], orig + 4.0])),
        orig,
    )
    changed = new > orig + 0.25
    diff = (abs(orig - y) - abs(new - y)) * changed
    return {
        "matched": len(x),
        "eligible": int(allow.sum()),
        "changed": int(changed.sum()),
        "distinctChanged": len(set(zip(loc[changed, 0], ids[changed]))),
        "deniedMovingOptionsChanged": int(sum(changed & (loc[:, 3] > 0))),
        "overstatements": int(sum(changed & (new > y + 0.8))),
        "newMotionOnStoppedOrOpposing": int(sum(changed & (y <= 0.3) & (new > 1.0))),
        "errorReductionMps": round(float(diff.sum()), 3),
        "underFourRecovered": int(sum(changed & (orig < y - 4) & (new >= y - 4))),
    }


def run(src, out):
    out.mkdir(parents=True, exist_ok=True)
    data = {
        k: load(src, s)
        for k, s in [("train", 8421), ("validation", 17389), ("test", 29443)]
    }
    x, y, loc, ids = data["train"]
    keys = [f"{a}-{b}" for a, b in zip(loc[:, 0], ids)]
    cs = {k: keys.count(k) for k in set(keys)}
    weights = np.asarray([1 / np.sqrt(cs[k]) for k in keys])
    reports = []
    best = None
    for quantile in (0.07, 0.16):
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=110,
            max_leaf_nodes=12,
            min_samples_leaf=18,
            l2_regularization=1.0,
            learning_rate=0.08,
            early_stopping=False,
            random_state=209011,
        ).fit(x, y, sample_weight=weights)
        packed = forest(model)
        val, train = [model.predict(data[sp][0]) for sp in ("validation", "train")]
        for margin in (1.0, 2.0, 3.5, 5.0, 7.0):
            ds = {
                sp: grade(data[sp], z, margin)
                for sp, z in [("train", train), ("validation", val)]
            }
            row = {"quantile": quantile, "margin": margin, **ds}
            reports.append(row)
            usable = all(
                z["changed"]
                and z["deniedMovingOptionsChanged"]
                and z["distinctChanged"] >= 3
                and z["errorReductionMps"] > 0
                and not z["overstatements"]
                and not z["newMotionOnStoppedOrOpposing"]
                for z in ds.values()
            )
            key = (
                ds["validation"]["deniedMovingOptionsChanged"],
                ds["validation"]["errorReductionMps"],
                -margin,
            )
            if usable and (best is None or key > best[0]):
                best = key, model, packed, row
    receipt = {"fits": reports, "selected": None, "passed": False}
    if best is not None:
        _, model, packed, row = best
        est = model.predict(data["test"][0])
        np.testing.assert_allclose(
            est, [estimate(packed, v) for v in data["test"][0]], atol=1e-6
        )
        z = grade(data["test"], est, row["margin"])
        receipt.update(
            selected=[row["quantile"], row["margin"]],
            heldout=z,
            passed=bool(
                z["deniedMovingOptionsChanged"]
                and z["distinctChanged"] >= 3
                and not z["overstatements"]
                and not z["newMotionOnStoppedOrOpposing"]
                and z["errorReductionMps"] > 0
            ),
        )
        if receipt["passed"]:
            (out / "motion.json").write_text(
                json.dumps(
                    {"model": packed, "margin": row["margin"]}, separators=(",", ":")
                )
                + "\n"
            )
    (out / "report.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "fits"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
