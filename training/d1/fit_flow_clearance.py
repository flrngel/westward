"""Fit conservative range and motion from tracked windshield texture on independent commutes."""

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from fit_lead_clearance import pace


def data(p, seed):
    rr = [json.loads(l) for l in (p / f"{seed}.jsonl").open()]
    if json.loads((p / f"{seed}-complete.json").read_text())["count"] != len(rr):
        raise ValueError("Incomplete archive")
    x = np.array([q["x"] for q in rr])
    y = np.array([q["y"] if q["y"] is not None else [-1, 0] for q in rr])
    loc = np.array([[q["section"], q["frame"]] for q in rr])
    return x, y, loc


def matrix(x, flow):
    if not flow:
        return x[:, :11]
    return np.c_[
        x,
        x[:, 13] - x[:, 3],
        x[:, 14] - x[:, 3],
        x[:, 0] * x[:, 16],
        np.minimum(x[:, 14], x[:, 13]) - x[:, 3],
    ]


def models(train, flow):
    x, y, loc = train
    xx = matrix(x, flow)
    lead = x[:, 3].clip(0)
    gap = x[:, 0]
    yv = y[:, 1]
    yg = y[:, 0]
    real = yg >= 0
    positives = (
        real
        & (yv > lead + 1.0)
        & (yv > 1.0)
        & (yg > 4)
        & (pace(x[:, 2], yg, yv) > pace(x[:, 2], gap, lead) + 0.4)
    )
    opts = dict(
        max_iter=100,
        max_leaf_nodes=9,
        min_samples_leaf=24,
        l2_regularization=3.0,
        random_state=241,
    )
    cc = HistGradientBoostingClassifier(**opts).fit(xx, positives)
    vv = HistGradientBoostingRegressor(loss="quantile", quantile=0.12, **opts).fit(
        xx[real], yv[real]
    )
    gg = HistGradientBoostingRegressor(loss="quantile", quantile=0.93, **opts).fit(
        xx[real], gap[real] - yg[real]
    )
    return cc, vv, gg


def raw(ds, model, flow):
    x, y, loc = ds
    xx = matrix(x, flow)
    return model[0].predict_proba(xx)[:, 1], model[1].predict(xx), model[2].predict(xx)


def grade(ds, pred, cut, margin, extra, flow, max_delta=2.0):
    x, y, loc = ds
    prob, lower, loss = pred
    lead = x[:, 3].clip(0)
    gap = x[:, 0]
    ego = x[:, 2]
    yg, yv = y.T
    newg = np.maximum(0, gap - np.maximum(0, loss + extra))
    newv = np.maximum(0, np.minimum(lead + max_delta, lower - margin))
    if flow:
        newv = np.minimum(newv, np.maximum(0, np.minimum(x[:, 13], x[:, 14]) - 0.3))
    support = (ego > 1.5) & (prob >= cut) & (newv > lead + 0.65)
    if flow:
        support &= (
            (x[:, 11] >= 2)
            & (np.minimum(x[:, 13], x[:, 14]) > lead + 0.5)
            & (x[:, 15] < 6.0)
            & (x[:, 19] > 0.25)
        )
    old = pace(ego, gap, lead)
    nf = pace(ego, newg, newv)
    truth = pace(ego, yg.clip(0), yv)
    move = support & (nf > old + 0.35)
    adj = old + np.where(move, np.minimum(0.8, nf - old), 0)
    return dict(
        changes=int(move.sum()),
        windows=len(set((s, f // 300) for s, f in loc[move])),
        badAssociation=int(sum(move & (yg < 0))),
        stopped=int(sum(move & (yv <= 0.6))),
        optimisticGap=int(sum(move & (newg > yg + 0.5))),
        optimisticSpeed=int(sum(move & (newv > yv + 0.75))),
        optimisticPace=int(sum(move & (adj > truth + 0.25))),
        progressErrorReductionMps=round(
            float(sum(abs(old - truth) - abs(adj - truth))), 5
        ),
    )


def qualifies(r):
    return (
        r["windows"] >= 3
        and r["changes"] >= 4
        and r["progressErrorReductionMps"] > 1.5
        and not any(
            r[k]
            for k in (
                "badAssociation",
                "stopped",
                "optimisticGap",
                "optimisticSpeed",
                "optimisticPace",
            )
        )
    )


def fit(src, out, wide=False):
    out.mkdir(exist_ok=True, parents=True)
    ds = [data(src, s) for s in (8421, 17389, 29443)]
    rep = {"examples": [len(z[0]) for z in ds], "seeds": [8421, 17389, 29443]}
    for flow in (False, True):
        m = models(ds[0], flow)
        pr = raw(ds[1], m, flow)
        scores = []
        for cut in (0.55, 0.70, 0.82, 0.92, 0.97):
            for margin in (0.4, 1.0, 1.6):
                for extra in (0.0, 0.5, 1.5, 3.0):
                    for delta in (3.0, 4.5, 6.0) if wide else (2.0,):
                        r = grade(ds[1], pr, cut, margin, extra, flow, delta)
                        scores.append(((cut, margin, extra, delta), r))
        cand = sorted(
            [z for z in scores if qualifies(z[1])],
            key=lambda z: -z[1]["progressErrorReductionMps"],
        )
        item = dict(qualified=False, validation=scores)
        if cand:
            params, v = cand[0]
            ind = grade(ds[2], raw(ds[2], m, flow), *params[:3], flow, params[3])
            item.update(
                selected=params, validationBest=v, test=ind, qualified=qualifies(ind)
            )
            if item["qualified"] and flow:
                import joblib

                joblib.dump(m, out / "optical-fit.joblib")
        rep["optical" if flow else "withoutOpticalFlow"] = item
    (out / "report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--wide",
        action="store_true",
        help="Use the independently tracked optical speed as a second upper bound",
    )
    fit(**vars(p.parse_args()))
