"""A camera can report a visible, rear-facing vehicle's brake lamps. A front view does not report release."""

import sys
import os, json, numpy as np
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier

o = Path(sys.argv[1])


def data(s):
    a = np.load(o / f"lamps-{s}.npz")
    return a["x"], a["y"], a["meta"], a["unmatched"]


def labels(y):
    return np.where(y[:, 1] > 0.72, 1 + y[:, 0].astype(int), 0)


def scores(p, y, m, cut, k):
    chosen = p >= cut
    truth = labels(y) == k
    return dict(
        n=int(sum(chosen)),
        distinct=len(
            set(zip(m[chosen, 0], m[chosen, 2], m[chosen, 1].astype(int) // 360))
        ),
        precision=float(truth[chosen].mean()) if chosen.any() else 0.0,
        recall=float(sum(chosen & truth) / max(1, sum(truth))),
    )


def run():
    x, y, _, _ = data(8421)
    xx, yy, mm, _ = data(17389)
    model = HistGradientBoostingClassifier(
        max_iter=105,
        max_leaf_nodes=13,
        learning_rate=0.075,
        min_samples_leaf=26,
        l2_regularization=3,
        early_stopping=False,
        random_state=602,
    ).fit(x, labels(y))
    p = model.predict_proba(xx)
    choices = {}
    table = {}
    for k in (1, 2):
        checks = [
            (t, scores(p[:, k], yy, mm, t, k))
            for t in (0.60, 0.72, 0.8, 0.88, 0.93, 0.97, 0.989, 0.996)
        ]
        table[k] = checks
        choices[k] = next(
            (
                q
                for q, v in checks
                if v["precision"] >= 0.976
                and v["distinct"] >= 25
                and v["recall"] >= 0.11
            ),
            None,
        )
    res = dict(
        training=len(x),
        validation=len(xx),
        cuts=choices,
        calibration=table,
        passed=False,
    )
    if all(q is not None for q in choices.values()):
        a, b, c, u = data(29443)
        pp = model.predict_proba(a)
        mu = model.predict_proba(u)
        v = {k: scores(pp[:, k], b, c, choices[k], k) for k in (1, 2)}
        # No labels for ambiguous geometric matches. Their emissions are disclosed separately.
        passed = all(
            s["precision"] >= 0.955 and s["distinct"] >= 18 and s["recall"] >= 0.08
            for s in v.values()
        )
        res.update(
            independent=v,
            independentRows=len(a),
            unmatchedSampled=len(u),
            unmatchedEmits=[int(sum(mu[:, k] >= choices[k])) for k in (1, 2)],
            passed=bool(passed),
        )
        if passed:

            def tree(t):
                return [
                    [float(n["value"])]
                    if n["is_leaf"]
                    else [
                        int(n["feature_idx"]),
                        float(n["num_threshold"]),
                        int(n["left"]),
                        int(n["right"]),
                    ]
                    for n in t.nodes
                ]

            forest = [
                dict(
                    bias=float(model._baseline_prediction[0, k]),
                    trees=[tree(t[k]) for t in model._predictors],
                )
                for k in range(3)
            ]
            (o / "brake-observation.json").write_text(
                json.dumps(
                    dict(
                        classes=["other", "unlit", "lit"], cuts=choices, models=forest
                    ),
                    separators=(",", ":"),
                )
                + "\n"
            )
    (o / "quality.json").write_text(json.dumps(res, indent=2) + "\n")
    print({k: v for k, v in res.items() if k != "calibration"})


if __name__ == "__main__":
    run()
