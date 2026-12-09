import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def read(root, s):
    d = np.load(root / f"{s}.npz")
    return d["x"], d["y"], d["meta"]


def pairs(x, y):
    X = []
    Y = []
    for j, delta in enumerate((0.65, 1.5, 3.0, 5.0), 1):
        # Same menu at runtime, with exactly the current cap and the braking reserve.
        eff = np.minimum(delta, np.maximum(0, x[:, 3] - x[:, 4]))
        X.extend(np.c_[x, eff])
        Y.extend(np.minimum(y[:, 0, j], y[:, 1, j]))
    return np.array(X), np.array(Y)


def choose(m, x, threshold):
    sel = np.zeros(len(x), int)
    for j, delta in enumerate((0.65, 1.5, 3.0, 5.0), 1):
        eff = np.minimum(delta, np.maximum(0, x[:, 3] - x[:, 4]))
        pred = m.predict(np.c_[x, eff])
        sel[(pred >= threshold) & (eff >= 0.45)] = j
    return sel


def score(m, data, cut):
    x, y, q = data
    sel = choose(m, x, cut)
    mask = sel > 0
    ii = np.arange(len(x))
    inc = y[ii, 3, sel] - y[:, 3, 0]
    gain = mask & (inc > 0.12)
    bad = mask & ((y[ii, 0, sel] < 0) | (y[ii, 1, sel] < -0.2))
    new = mask & ((y[ii, 0, sel] < 0) & (y[:, 0, 0] >= 0))
    threat = mask & ((y[ii, 2, sel] < 12) | (q[:, 3] > 0.5))
    return dict(
        rows=len(x),
        n=int(mask.sum()),
        gain=int(gain.sum()),
        risk=int(bad.sum()),
        newRisk=int(new.sum()),
        hazard=int(threat.sum()),
        sections=len(set(zip(q[gain, 0], q[gain, 1] // 360))),
        deltaMeters=float(inc[mask].sum()),
        meanMeters=float(inc[mask].mean()) if mask.any() else 0,
        minimum=float(np.nanmin(y[ii, 0, sel][mask])) if mask.any() else None,
    )


def run(root, O):
    O.mkdir(exist_ok=True, parents=True)
    tr = read(root, 8421)
    val = read(root, 17389)
    X, Y = pairs(*tr[:2])
    best = None
    table = []
    for alpha in (0.035, 0.08, 0.18):
        m = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=alpha,
            max_iter=115,
            learning_rate=0.055,
            max_leaf_nodes=12,
            min_samples_leaf=25,
            random_state=83,
        ).fit(X, np.clip(Y, -24, 65))
        for cut in (1, 2.8, 5, 7.5, 11, 15, 20):
            s = score(m, val, cut)
            print(alpha, cut, s, flush=True)
            table.append(dict(alpha=alpha, threshold=cut, score=s))
            if (
                s["sections"] >= 4
                and s["gain"] >= 15
                and s["newRisk"] == s["risk"] == s["hazard"] == 0
                and (not best or best[0] < s["deltaMeters"])
            ):
                best = (s["deltaMeters"], m, cut, alpha, s)
    if not best:
        (O / "report.json").write_text(
            json.dumps(dict(accepted=False, calibration=table), indent=2)
        )
        return
    _, m, cut, alpha, cal = best
    test = score(m, read(root, 29443), cut)
    passed = (
        test["sections"] >= 4
        and test["risk"] == test["newRisk"] == test["hazard"] == 0
        and test["gain"] >= 10
    )
    forest = dict(bias=float(m._baseline_prediction[0, 0]), trees=[])
    for (tr,) in m._predictors:
        forest["trees"].append(
            [
                [float(n["value"])]
                if n["is_leaf"]
                else [
                    int(n["feature_idx"]),
                    float(n["num_threshold"]),
                    int(n["left"]),
                    int(n["right"]),
                ]
                for n in tr.nodes
            ]
        )
    (O / "model.json").write_text(
        json.dumps(dict(threshold=cut, model=forest), separators=(",", ":"))
    )
    (O / "report.json").write_text(
        json.dumps(
            dict(
                accepted=passed,
                validation=cal,
                independent=test,
                calibration=table,
                alpha=alpha,
                cut=cut,
            ),
            indent=2,
        )
    )
    print("TEST", test, passed, flush=True)


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("output", type=Path)
    p = a.parse_args()
    run(p.root, p.output)
