"""Calibrate camera conflict forecasts against subsequent physical traffic on distinct seeds."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from safetensors.numpy import save_file
from drivers.local_vision.sweep_evidence import features, SweepEvidence


def data(d, seed):
    rows = [json.loads(l) for l in (d / f"{seed}.jsonl").open()]
    summary = json.loads((d / f"{seed}-summary.json").read_text())
    if len(rows) != sum(summary["groups"].values()) or any(
        r["seed"] != seed for r in rows
    ):
        raise ValueError("Incomplete physical sweep coverage")
    xs = np.stack(
        [
            features(
                r["actor"],
                r["case"],
                r["originSpeedMps"],
                r["nearCrossing"],
                r["junction"],
                r["extraReachM"],
            )
            for r in rows
        ]
    )
    y = np.array([r["clearanceM"] for r in rows])
    loc = [(r["section"], r["frame"], r["actor"]["id"]) for r in rows]
    return xs, y, loc


def grade(d, pr, criteria):
    x, y, loc = d
    risk, clear, margin = pr.T
    used = (risk <= criteria[0]) & (clear >= criteria[1]) & (margin > 1.5)
    bad = used & (y <= 0)
    soft = used & (y < 0.85)
    return dict(
        samples=len(y),
        witnessedOverlap=int((y <= 0).sum()),
        hints=int(used.sum()),
        uniqueActors=len({(s, t) for (s, f, t), e in zip(loc, used) if e}),
        windows=len({(s, f // 180) for (s, f, t), e in zip(loc, used) if e}),
        overlap=int(bad.sum()),
        narrow=int(soft.sum()),
        minMarginM=round(float(min(y[used])), 3) if used.any() else None,
        meanPredictedRisk=float(np.mean(risk)),
        brier=float(np.mean((risk - (y < 0.85)) ** 2)),
    )


def fit(corpus, out):
    out.mkdir(exist_ok=True, parents=True)
    ds = {
        k: data(corpus, s)
        for k, s in (("train", 8421), ("validation", 17389), ("test", 29443))
    }
    x, y, loc = ds["train"]
    target = np.c_[y < 0.85, y > 1.45, np.clip(y, -2, 7)]
    freq = Counter((s, i) for s, f, i in loc)
    wt = np.array([1 / np.sqrt(freq[s, i]) for s, f, i in loc])
    candidates = []
    best = None
    for leaf in (4, 10):
        m = ExtraTreesRegressor(
            n_estimators=56,
            min_samples_leaf=leaf,
            max_depth=10,
            max_features=0.80,
            random_state=264,
            n_jobs=1,
        ).fit(x, target, sample_weight=wt)
        preds = {k: m.predict(v[0]) for k, v in ds.items() if k != "test"}
        for risk in (0.025, 0.055, 0.10, 0.18):
            for clear in (0.76, 0.88, 0.95):
                criteria = (risk, clear)
                v = grade(ds["validation"], preds["validation"], criteria)
                tr = grade(ds["train"], preds["train"], criteria)
                candidates.append([leaf, risk, clear, v])
                key = (v["windows"], v["uniqueActors"], v["hints"])
                if (
                    v["windows"] >= 3
                    and v["overlap"] == tr["overlap"] == 0
                    and v["narrow"] == tr["narrow"] == 0
                    and (best is None or key > best[0])
                ):
                    best = key, m, criteria, v
    rep = dict(passed=False, validationSearch=candidates)
    if best:
        _, m, criteria, v = best
        trees = [v.tree_ for v in m.estimators_]
        sh = (len(trees), max(e.node_count for e in trees))
        f = np.full(sh, -2, "i4")
        c = np.zeros(sh, "f8")
        children = np.full((*sh, 2), -1, "i4")
        val = np.zeros((*sh, 3), "f8")
        for i, e in enumerate(trees):
            n = e.node_count
            f[i, :n] = e.feature
            c[i, :n] = e.threshold
            children[i, :n] = np.stack([e.children_left, e.children_right], axis=1)
            val[i, :n] = e.value[:, :, 0]
        path = out / "sweep-evidence.safetensors"
        save_file(
            dict(
                feature=f,
                cuts=c,
                children=children,
                values=val,
                criteria=np.asarray(criteria),
            ),
            str(path),
        )
        p = SweepEvidence(path)
        tested = 0
        for xx, _, _ in ds.values():
            np.testing.assert_allclose(
                [p.scores(z) for z in xx], m.predict(xx), atol=1e-8, rtol=0
            )
            tested += len(xx)
        test = grade(ds["test"], m.predict(ds["test"][0]), criteria)
        rep.update(
            passed=test["windows"] >= 3
            and test["narrow"] == 0
            and test["overlap"] == 0,
            selected=criteria,
            validation=v,
            independent=test,
            verified=tested,
        )
    (out / "report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    fit(**vars(p.parse_args()))
