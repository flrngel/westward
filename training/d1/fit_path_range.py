from pathlib import Path
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from drivers.local_vision.cruise import following_target


def data(seed, o):
    a = np.load(o / f"path-{seed}.npz")
    return a["x"], a["y"], a["meta"]


def restriction(x, y, m, delta):
    # Keep the emergency stop against the original measurement. Cap the
    # increase in displayed cruising clearance at one quarter of raw range.
    g = x[:, 1]
    # A possible body near either lane edge still owns its full nearer clearance.
    # An unmatched box alone cannot establish distant free space. Preserve the
    # camera measurement when the lower part of its body is obscured by closing.
    near = x[:, 43]
    evidence = (
        (near >= g + 2.0)
        & ((x[:, 17] > 0.5) | (g < 30))
        & (x[:, 7] > -2.0)
        & ((x[:, 17] < 0.5) | (x[:, 38] >= 0.4))
    )
    d = np.minimum(np.maximum(0, delta), np.minimum(7.0, 0.25 * g))
    d = np.where(evidence, np.minimum(d, np.maximum(0, near - g - 1.5)), 0.0)
    n = g + d
    truth = y[:, 0]
    old = np.array(
        [
            following_target(c, v, lead, gap)
            for v, gap, lead, c in zip(x[:, 0], g, x[:, 2], m[:, 3])
        ]
    )
    new = np.array(
        [
            following_target(c, v, lead, gap)
            for v, gap, lead, c in zip(x[:, 0], n, x[:, 2], m[:, 3])
        ]
    )
    use = (
        (d >= 0.45)
        & (new - old >= 0.12)
        & (g >= 6)
        & (np.minimum(y[:, 2], y[:, 5]) >= 0)
    )
    aa = (new - old)[use]
    over = (n - truth)[use]
    progress = use & (truth - g > 1)
    bad = use & (n > truth + 0.8)
    tight = use & (truth < 9) & (n > truth + 0.35)
    return dict(
        up=int(sum(use)),
        episodes=len(set(zip(m[use, 0], m[use, 1] // 360))),
        baselineErrorIfSelected=np.round(np.mean(abs(g[use] - truth[use])), 2)
        if len(aa)
        else 0,
        errorIfSelected=np.round(np.mean(abs(n[use] - truth[use])), 2)
        if len(aa)
        else 0,
        better=int(sum(progress)),
        over=int(sum(bad)),
        tight=int(sum(tight)),
        anyPerson=int(sum(use & (np.minimum(y[:, 2], y[:, 5]) < 18))),
        meanSpeedGain=float(np.mean(aa)) if len(aa) else 0,
        meanExcessMeters=float(np.mean(np.maximum(0, over))) if len(aa) else 0,
        mostOver=float(max(over, default=0)),
    )


def fit(o):
    x, y, m = data(8421, o)
    v, z, n = data(17389, o)
    tr = (
        np.minimum(y[:, 0], np.maximum(0, y[:, 3] - 0.8 * np.maximum(0, x[:, 2])))
        - x[:, 1]
    )
    hist = []
    opts = []
    for tau in (0.1, 0.22, 0.36, 0.5):
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=tau,
            learning_rate=0.075,
            max_iter=115,
            min_samples_leaf=13,
            max_leaf_nodes=13,
            random_state=367,
            early_stopping=False,
        ).fit(x, np.clip(tr, -22, 35))
        pred = model.predict(v)
        for margin in (0.6, 1.4, 2.4, 3.6, 5):
            k = restriction(v, z, n, pred - margin)
            hist.append({"tau": tau, "margin": margin, **k})
            if (
                k["episodes"] >= 6
                and k["up"] >= 20
                and k["over"] <= max(1, 0.025 * k["up"])
                and k["tight"] == 0
                and k["anyPerson"] == 0
                and k["errorIfSelected"] < k["baselineErrorIfSelected"] - 0.8
            ):
                opts.append((k["up"] * k["meanSpeedGain"], tau, margin, model, k))
    result = {"rows": [len(x), len(v)], "history": hist, "selected": None}
    if opts:
        _, tau, margin, model, stat = max(opts, key=lambda r: r[0])
        xx, yy, mm = data(29443, o)
        test = restriction(xx, yy, mm, model.predict(xx) - margin)
        result["selected"] = dict(
            tau=tau,
            margin=margin,
            calibration=stat,
            test=test,
            passed=bool(
                test["episodes"] >= 6
                and test["up"] >= 16
                and test["tight"] == 0
                and test["anyPerson"] == 0
                and test["over"] <= max(1, 0.04 * test["up"])
                and test["errorIfSelected"] < test["baselineErrorIfSelected"] - 0.6
            ),
        )
        print("held out", result["selected"], flush=True)
        if result["selected"]["passed"]:
            from drivers.local_vision.oncoming import estimate

            forest = {"bias": float(model._baseline_prediction[0, 0]), "trees": []}
            for (tree,) in model._predictors:
                forest["trees"].append(
                    [
                        [
                            int(a["feature_idx"]),
                            float(a["num_threshold"]),
                            int(a["left"]),
                            int(a["right"]),
                        ]
                        if not a["is_leaf"]
                        else [float(a["value"])]
                        for a in tree.nodes
                    ]
                )
            delta = np.asarray([estimate(forest, z) for z in xx])
            assert np.max(np.abs(delta - model.predict(xx))) < 1e-5
            (o / "path-range.json").write_text(
                json.dumps(dict(model=forest, margin=margin), separators=(",", ":"))
                + "\n"
            )
    else:
        print(
            "no validation candidate; leading alternatives",
            sorted(hist, key=lambda k: (k["tight"] > 0, k["over"], -k["up"]))[:3],
        )
    (o / "geometry-evaluation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Calibrate lower bounds on usable range and verify a held-out seed."
    )
    p.add_argument("data", type=Path)
    fit(p.parse_args().data)
