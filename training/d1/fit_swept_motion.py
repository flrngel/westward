"""Fit motion only where every future near-edge observation and a real rejected path support it."""

import argparse, json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from fit_windshield_clearance import supported
from fit_windshield_expansion import forest
from drivers.local_vision.oncoming import estimate


def run(labels, needs, out):
    out.mkdir(exist_ok=True, parents=True)

    def data(seed):
        with np.load(labels / f"{seed}.npz") as f:
            x, e, loc, ids = (f[k] for k in ("X", "Y", "loc", "ids"))
        need = np.load(needs / f"{seed}.npy")
        scale = np.arange(5, 16) / 5 - 0.8
        # Reserve half an ego length at every sampled time before assigning any
        # positive training target. Neither the current body nor the imminent
        # 0.8 seconds of its prediction move.
        safe = ((e[:, 5:] - 2.33) / scale).min(axis=1)
        return x, e, loc, ids, need, safe

    ds = {
        k: data(s) for k, s in [("train", 8421), ("validation", 17389), ("test", 29443)]
    }

    def grade(d, pred, margin):
        x, e, loc, ids, need, y = d
        scale = np.arange(5, 16) / 5 - 0.8
        adj = np.maximum(
            0,
            np.minimum.reduce(
                [pred - margin, np.full(len(x), 7.0), np.maximum(0, x[:, 0] - x[:, -2])]
            ),
        )
        use = supported(x) & (adj >= 0.5)
        rel = use & (need <= adj)
        reserve = (e[:, 5:] - adj[:, None] * scale).min(axis=1)
        count = lambda mask: len(set(zip(loc[mask, 0], ids[mask])))
        return dict(
            observed=len(x),
            eligible=int(use.sum()),
            touchedDenials=int((use & (loc[:, 3] > 0)).sum()),
            potentiallyOpened=int(rel.sum()),
            independentActors=count(rel),
            overshoots=int((use & (reserve < 0)).sum()),
            minReserveM=float(reserve[use].min()) if use.any() else None,
        )

    x, e, loc, ids, need, y = ds["train"]
    freq = Counter(zip(loc[:, 0], ids))
    weights = [
        (1 + 2 * int(k > 0)) / np.sqrt(freq[s, i])
        for s, i, k in zip(loc[:, 0], ids, loc[:, 3])
    ]
    fits = []
    best = None
    for a in (0.08, 0.19, 0.31):
        m = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=a,
            max_iter=175,
            max_leaf_nodes=15,
            min_samples_leaf=16,
            learning_rate=0.07,
            l2_regularization=1,
            early_stopping=False,
            random_state=215021,
        ).fit(x, np.clip(y, -45, 40), sample_weight=weights)
        pred = {k: m.predict(ds[k][0]) for k in ("train", "validation")}
        for margin in (0.8, 1.8, 3.2, 5, 7):
            z = {k: grade(ds[k], pred[k], margin) for k in pred}
            fits.append(dict(q=a, margin=margin, **z))
            if not all(
                t["independentActors"] >= 2
                and t["minReserveM"] >= 1.0
                and not t["overshoots"]
                for t in z.values()
            ):
                continue
            k = (
                z["validation"]["independentActors"],
                z["validation"]["potentiallyOpened"],
                z["validation"]["minReserveM"],
            )
            if best is None or k > best[0]:
                best = k, a, m, margin
    rep = dict(fits=fits, selected=None, passed=False)
    if best:
        _, a, m, margin = best
        packed = forest(m)
        pred = m.predict(ds["test"][0])
        np.testing.assert_allclose(
            pred, [estimate(packed, x.tolist()) for x in ds["test"][0]], atol=1e-6
        )
        g = grade(ds["test"], pred, margin)
        rep.update(
            selected=[a, margin],
            independent=g,
            passed=g["independentActors"] >= 2 and not g["overshoots"],
        )
        if rep["passed"]:
            (out / "model.json").write_text(
                json.dumps(dict(forest=packed, margin=margin))
            )
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print({k: v for k, v in rep.items() if k != "fits"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("labels", "needs", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
