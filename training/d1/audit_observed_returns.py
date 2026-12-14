"""Audit whether observational native returns transfer to physically paired wait and proceed choices.

Fit nuisance effects by leaving whole native route sections out. An observation
is usable only if both choices had appreciable probability. This diagnostic never
exports a driving policy or treats observational differences as causal evidence.
"""

import argparse, json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
from native_decision_windows import scene_input


def run(args):
    x = np.load(args.observed / "8421.npz")
    SEED = 202019
    targets = {k: [] for k in ("train", "validation", "test")}
    for sp in targets:
        for n, src in enumerate(args.paired):
            for l in (src / f"{sp}.jsonl").open():
                d = json.loads(l)
                i = d["input"]
                y = d["target"]
                if set(i["menu"]) != {"yield", "proceed"}:
                    continue
                if i["seed"] == 61583:
                    raise ValueError("Scored seed in paired audit")
                if y.get("continuedGainM") is None:
                    continue
                targets[sp].append((scene_input(i["state"]), y, n))
    y = x["y"]
    mask = x["offers"][:, 2].astype(bool) & np.isin(x["choices"], [0, 2])
    X = x["x"][mask]
    T = (x["choices"][mask] == 2).astype(float)
    G = x["loc"][mask, 0]
    Y = y[mask, :3].copy()
    Y -= y[mask, 3:] * np.array([14.0, 38.0, 120.0])
    lookup = {}
    for horizon in (0, 1, 2):
        for minleaf in (5, 16):
            m = np.zeros(len(X))
            e = m.copy()
            for it, iv in GroupKFold(n_splits=4).split(X, T, G):
                a = ExtraTreesRegressor(
                    n_estimators=64,
                    min_samples_leaf=minleaf,
                    random_state=SEED,
                    n_jobs=1,
                ).fit(X[it], Y[it, horizon])
                p = ExtraTreesClassifier(
                    n_estimators=64,
                    min_samples_leaf=minleaf,
                    random_state=SEED,
                    n_jobs=1,
                ).fit(X[it], T[it])
                m[iv] = a.predict(X[iv])
                e[iv] = p.predict_proba(X[iv])[:, 1]
            t = T - e
            keep = (e > 0.07) & (e < 0.93) & (np.abs(t) > 0.04)
            pseudo = (Y[keep, horizon] - m[keep]) / t[keep]
            mod = ExtraTreesRegressor(
                n_estimators=96,
                max_depth=5,
                min_samples_leaf=7,
                random_state=SEED,
                n_jobs=1,
            ).fit(X[keep], pseudo, sample_weight=t[keep] ** 2)
            row = {
                "horizon": (3, 10, 30)[horizon],
                "leaf": minleaf,
                "samples": int(sum(keep)),
                "forward": int(sum(T[keep])),
            }
            for sp, items in targets.items():
                XX = np.stack([a for a, _, _ in items])
                pred = mod.predict(XX)
                row[sp] = {}
                for n in range(len(args.paired)):
                    ids = [
                        ii
                        for ii, (a, b, nn) in enumerate(items)
                        if nn == n
                        and b.get("continuedGainM") is not None
                        and abs(b["continuedGainM"]) > 0.8
                    ]
                    actual = np.asarray([items[k][1]["continuedGainM"] for k in ids])
                    p = pred[ids]
                    row[sp][n] = [
                        len(ids),
                        int(sum((p > 0) == (actual > 0))),
                        int(sum(actual > 0)),
                        float(np.nan_to_num(spearmanr(p, actual).statistic))
                        if len(ids) > 2
                        else None,
                        list(np.percentile(p, [20, 50, 80]).round(2))
                        if len(ids)
                        else [],
                    ]
            lookup[f"{horizon}-{minleaf}"] = row
            print(row, flush=True)
    args.output.write_text(json.dumps(lookup, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("paired", type=Path, nargs="+")
    run(p.parse_args())
