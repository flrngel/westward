"""Learn when independent motion of a reconstructed vehicle supports a higher minimum leader speed."""

import argparse, json
from pathlib import Path
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)


def matrix(d):
    x = d[:, 6:]
    old = x[:, 0]
    return np.column_stack(
        (
            x,
            x[:, 7] - old,
            x[:, 20] - old,
            x[:, 7] - x[:, 20],
            x[:, 2] / np.maximum(x[:, 1], 1),
            np.minimum(x[:, 7], x[:, 20]) - old,
        )
    )


def grade(d, inc):
    y = d[:, 4]
    old = d[:, 6]
    new = old + inc
    on = inc > 0
    return dict(
        samples=len(d),
        changed=int(on.sum()),
        separateWindows=len(
            {(int(a), int(b), int(c // 300)) for a, b, c in d[on][:, [0, 2, 3]]}
        ),
        stopped=int(sum(on & (y < 0.6))),
        unsupported=int(sum(on & (d[:, 5] == 0))),
        overstated=int(sum(on & (new > y + 0.75))),
        improvementMpsSum=float(sum(abs(old - y) - abs(new - y))),
    )


def fit(src, out):
    ds = {
        seed: np.load(src / f"{seed}.npy", allow_pickle=False)
        for seed in (8421, 11003, 152003, 152009, 17389, 29443)
    }
    tr = np.concatenate([ds[i] for i in (8421, 11003, 152003, 152009)])
    va = ds[17389]
    te = ds[29443]
    x = matrix(tr)
    y = tr[:, 4] - tr[:, 6]
    # Equalize the loss across teacher routes, long native segments and adjacent observations at one queue.
    groups = [(int(a[0]), int(a[1]), int(a[2]), int(a[3] // 300)) for a in tr]
    from collections import Counter

    count = Counter(groups)
    w = np.array([1 / np.sqrt(count[g]) for g in groups])
    w /= w.mean()
    m = HistGradientBoostingClassifier(
        max_iter=90,
        max_leaf_nodes=9,
        min_samples_leaf=16,
        l2_regularization=2,
        early_stopping=False,
        random_state=23101,
    )
    reg = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.52,
        max_iter=90,
        max_leaf_nodes=9,
        min_samples_leaf=16,
        l2_regularization=2,
        early_stopping=False,
        random_state=23103,
    )
    m.fit(x, (y >= 1.1) & (tr[:, 5] == 1), sample_weight=w)
    reg.fit(x, np.clip(y, -8, 10), sample_weight=w)

    def forecast(d, cut, margin):
        x = matrix(d)
        v = x[:, 0]
        supported = (
            (x[:, 7] > v + 0.75)
            & (x[:, 13] >= 0.4)
            & (x[:, 16] >= 2)
            & (abs(x[:, 8]) < 1.6)
            & (x[:, 4] < 5)
        )
        confidence = m.predict_proba(x)[:, 1]
        inc = np.minimum(np.minimum(reg.predict(x) - margin, x[:, 7] - v), 1.6)
        return np.where(supported & (confidence >= cut) & (inc >= 0.65), inc, 0)

    best = None
    reps = []
    for cut in (0.55, 0.65, 0.75, 0.85, 0.92, 0.97):
        for mar in (0.0, 0.5, 1.0):
            z = grade(va, forecast(va, cut, mar))
            reps.append([cut, mar, z])
            if (
                z["separateWindows"] >= 3
                and not (z["stopped"] or z["unsupported"] or z["overstated"])
                and z["improvementMpsSum"] > 3
            ):
                k = z["improvementMpsSum"]
                if not best or k > best[0]:
                    best = k, cut, mar
    r = dict(
        passed=False,
        trainSeeds=[8421, 11003, 152003, 152009],
        validationSeed=17389,
        testSeed=29443,
        counts={k: len(d) for k, d in ds.items()},
        validation=reps,
    )
    if best:
        _, cut, mar = best
        z = grade(te, forecast(te, cut, mar))
        r.update(
            selected=[cut, mar],
            independent=z,
            passed=z["separateWindows"] >= 3
            and not (z["stopped"] or z["unsupported"] or z["overstated"])
            and z["improvementMpsSum"] > 3,
        )
        if r["passed"]:
            import joblib

            out.mkdir(exist_ok=True, parents=True)
            joblib.dump((m, reg), out / "local-fit.joblib")
    out.mkdir(exist_ok=True, parents=True)
    (out / "report.json").write_text(json.dumps(r, indent=2))
    print({k: v for k, v in r.items() if k != "validation"})
    print(
        "Largest validation coverage",
        max(
            ((z["changed"], z["overstated"], z["unsupported"]) for _, _, z in reps),
            default=None,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "out"):
        p.add_argument(k, type=Path)
    fit(**vars(p.parse_args()))
