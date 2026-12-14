"""Fit a cautious moving-lead correction and test it on wholly separate traffic seeds."""

import argparse, json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from fit_windshield_expansion import forest


def recipe(fits, x, margin):
    lower = np.min(np.stack([m.predict(x) for m in fits]), axis=0) - margin
    # Demand support from both apparent scale and wheel-compensated optical range.
    geometric = np.minimum(x[:, 10], np.maximum(x[:, 11], x[:, 12]))
    correction = np.clip(np.minimum(lower, geometric) - x[:, 0], 0, 1.8)
    return np.where(
        (correction >= 0.7)
        & (x[:, 0] >= 0.8)
        & (x[:, 6] >= 2)
        & (x[:, 10:13].min(1) > 1.0)
        & (x[:, 4] <= 4),
        correction,
        0,
    )


def grade(d, inc):
    x = d[:, 4:]
    y = d[:, 2]
    on = inc > 0
    old = x[:, 0]
    new = old + inc
    return {
        "samples": len(y),
        "changed": int(on.sum()),
        "independentIntervals": len(set((int(i), int(j // 300)) for i, j in d[on, :2])),
        "underestimationReduction": float(
            np.sum(np.maximum(0, y - old) - np.maximum(0, y - new))
        ),
        "absoluteErrorReduction": float(np.sum(abs(y - old) - abs(y - new))),
        "newOrWorseOvershoots": int(sum(on & (new > y + 0.75))),
        "unsupportedIncreases": int(sum(on & (d[:, 3] == 0))),
        "stoppedIncreases": int(sum(on & (y < 0.6))),
    }


def run(src, out):
    tr, va, te = (
        np.load(src / (str(s) + ".npy"), allow_pickle=False)
        for s in (8421, 17389, 29443)
    )
    if any(
        x.ndim != 2 or x.shape[1] != 25 or not np.isfinite(x).all()
        for x in (tr, va, te)
    ):
        raise ValueError("Incomplete measured histories")
    best = None
    attempts = []
    for q in (0.22, 0.4):
        fits = []
        for section in sorted(set(tr[:, 0])):
            d = tr[tr[:, 0] != section]
            m = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=70,
                max_leaf_nodes=9,
                min_samples_leaf=18,
                l2_regularization=2,
                early_stopping=False,
                random_state=22903,
            )
            m.fit(d[:, 4:], d[:, 2])
            fits.append(m)
        for margin in (0.0, 0.6, 1.2, 1.8, 2.4, 3.0):
            z = grade(va, recipe(fits, va[:, 4:], margin))
            attempts.append([q, margin, z])
            if (
                z["newOrWorseOvershoots"]
                or z["unsupportedIncreases"]
                or z["stoppedIncreases"]
                or z["independentIntervals"] < 3
                or z["absoluteErrorReduction"] <= 3
            ):
                continue
            key = z["absoluteErrorReduction"]
            if best is None or key > best[0]:
                best = key, q, margin, fits
    out.mkdir(exist_ok=True, parents=True)
    r = {
        "trainSeed": 8421,
        "validationSeed": 17389,
        "testSeed": 29443,
        "validation": attempts,
        "passed": False,
    }
    if best:
        _, q, margin, fits = best
        z = grade(te, recipe(fits, te[:, 4:], margin))
        r.update(
            selected=[q, margin],
            independent=z,
            passed=z["newOrWorseOvershoots"]
            == z["unsupportedIncreases"]
            == z["stoppedIncreases"]
            == 0
            and z["independentIntervals"] >= 3
            and z["absoluteErrorReduction"] > 3,
        )
        if r["passed"]:
            (out / "calibration.json").write_text(
                json.dumps({"forests": [forest(m) for m in fits], "margin": margin})
            )
    (out / "report.json").write_text(json.dumps(r, indent=2))
    print({k: v for k, v in r.items() if k != "validation"})
    print(
        "Validation corrections and unsafe increases",
        [(a, b, z["changed"], z["newOrWorseOvershoots"]) for a, b, z in attempts],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
