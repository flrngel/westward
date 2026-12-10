"""Fit a residual forecast of leader speed six to twelve seconds ahead."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from drivers.local_vision.oncoming import estimate


def read(o, seed):
    with np.load(o / f"{seed}.npz") as z:
        x = z["x"]
        y = z["y"][:, 2] / 6
        meta = z["m"]
    # Do not give a long queue or its overlapping windows extra votes.
    seen = set()
    ii = []
    for i, (key, f) in enumerate(zip(meta, x)):
        k = (
            int(key[0]),
            int(key[1]) // 720,
            int(key[2]),
            tuple((f * 2).round().astype(int)),
        )
        if k not in seen:
            seen.add(k)
            ii.append(i)
    if seed != 8421:
        ii = [i for i in ii if meta[i, 3]]
    return x[ii], y[ii], meta[ii]


def scores(x, y, p, meta):
    base = x[:, 2].clip(0, 24)
    loss = np.abs(p - y)
    old = np.abs(base - y)
    moving = base > 2.2
    newqueue = moving & (y < 1.5)
    slow = moving & (p < 2.4)
    true = slow & newqueue
    # Distinct disjoint time blocks, not a claim of independent trips.
    block = lambda mask: len({(int(s), int(f) // 720) for s, f, *_ in meta[mask]})
    return {
        "rows": len(x),
        "blocks": block(np.ones(len(x), bool)),
        "MAE": float(loss.mean()),
        "baseMAE": float(old.mean()),
        "movingMAE": float(loss[moving].mean()),
        "movingBaseMAE": float(old[moving].mean()),
        "moving": int(moving.sum()),
        "developingQueues": int(newqueue.sum()),
        "anticipated": int(true.sum()),
        "predictionBlocks": block(slow),
        "correctBlocks": block(true),
        "precision": float(true.sum() / max(1, slow.sum())),
        "falseStops": int((slow & (y > 3)).sum()),
    }


def usable(q):
    return (
        q["MAE"] < q["baseMAE"] * 0.93
        and q["movingMAE"] < q["movingBaseMAE"] * 0.95
        and q["correctBlocks"] >= 2
        and q["precision"] >= 0.65
    )


def run(source, o):
    o.mkdir(parents=True, exist_ok=True)
    S, V, H = (read(source, n) for n in (8421, 17389, 29443))
    x, y, mt = S
    keys = [(int(s), int(f) // 720) for s, f, *_ in mt]
    c = Counter(keys)
    w = np.array([1 / c[k] for k in keys])
    w /= w.mean()
    best = None
    report = {"calibration": [], "passed": False}
    for leaf in (5, 11):
        for eta in (0.035, 0.10):
            m = HistGradientBoostingRegressor(
                max_iter=75,
                learning_rate=eta,
                max_leaf_nodes=leaf,
                min_samples_leaf=12,
                l2_regularization=4,
                early_stopping=False,
                random_state=150,
            ).fit(x, y - x[:, 2].clip(0, 24), sample_weight=w)
            for blend in (0.55, 0.8, 1.0):
                xx, yy, mm = V
                base = xx[:, 2].clip(0, 24)
                pp = np.clip(base + blend * m.predict(xx) * (base > 2.2), 0, 24)
                q = scores(xx, yy, pp, mm)
                report["calibration"].append([leaf, eta, blend, q])
                rank = (-q["movingMAE"], -q["MAE"])
                if usable(q) and (not best or rank > best[0]):
                    best = (rank, leaf, eta, blend, m, q)
    if best:
        _, leaf, eta, blend, m, v = best
        xx, yy, mm = H
        bb = m.predict(xx)
        base = xx[:, 2].clip(0, 24)
        q = scores(xx, yy, np.clip(base + blend * bb * (base > 2.2), 0, 24), mm)
        report.update(
            independent=q, passed=usable(q), selected=[leaf, eta, blend], validation=v
        )
        if report["passed"]:
            forest = {"bias": float(m._baseline_prediction[0, 0]), "trees": []}
            for (tr,) in m._predictors:
                forest["trees"].append(
                    [
                        [float(k["value"])]
                        if k["is_leaf"]
                        else [
                            int(k["feature_idx"]),
                            float(k["num_threshold"]),
                            int(k["left"]),
                            int(k["right"]),
                        ]
                        for k in tr.nodes
                    ]
                )
            parsed = json.loads(json.dumps(forest))
            np.testing.assert_allclose(
                [estimate(parsed, rr.astype("f8")) for rr in xx], bb, atol=1e-6
            )
            (o / "forecast.json").write_text(
                json.dumps({"forest": forest, "blend": blend}, separators=(",", ":"))
            )
            report["verifiedAfterReload"] = len(xx)
    (o / "report.json").write_text(json.dumps(report, indent=2))
    print(
        "selected",
        report.get("selected"),
        report.get("independent"),
        "best validation",
        min(report["calibration"], key=lambda x: x[3]["movingMAE"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
