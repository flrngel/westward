"""Calibrate progress jointly against the nearest body's clearance and its measured future motion."""

import argparse, json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from drivers.local_vision.cruise import following_target, stopping_speed
from fit_visible_lead import matrix


def input_matrix(d):
    # The earlier speed-only matrix places the first sensed feature at column six.
    return matrix(np.delete(d, 6, axis=1))


def pace(ego, gap, lead):
    return np.array(
        [
            following_target(17.8816, float(v), float(u), float(g))
            for v, g, u in zip(ego, gap, lead, strict=True)
        ]
    )


def grade(d, models, cut, extra):
    conf, velocity, depth = models
    x = input_matrix(d)
    ego = x[:, 1]
    gap = x[:, 2]
    lead = x[:, 0]
    vnew = np.minimum(np.minimum(lead + 2.0, x[:, 7]), velocity.predict(x) - 0.5)
    gnew = np.maximum(0.0, gap - np.maximum(0.0, depth.predict(x) + extra))
    # This lookup uses a constant speed ceiling to compare local following only.
    # It cannot give the driver a higher route limit or alter a stop requirement.
    raw = pace(ego, gap, lead)
    next_ = pace(ego, gnew, vnew.clip(0))
    truth = pace(ego, d[:, 6], d[:, 4])
    support = (
        (x[:, 7] > lead + 0.75)
        & (x[:, 16] >= 2)
        & (abs(x[:, 8]) < 1.6)
        & (x[:, 4] < 5)
        & (x[:, 13] >= 0.4)
    )
    change = (
        support
        & (conf.predict_proba(x)[:, 1] >= cut)
        & (next_ > raw + 0.35)
        & (vnew > lead + 0.65)
    )
    delta = np.where(change, np.minimum(0.8, next_ - raw), 0.0)
    adjusted = raw + delta
    return dict(
        changed=int(sum(change)),
        intervals=len(
            {(int(a), int(b), int(f // 300)) for a, b, f in d[change][:, [0, 2, 3]]}
        ),
        stopped=int(sum(change & (d[:, 4] <= 0.6))),
        unsupported=int(sum(change & (d[:, 5] == 0))),
        optimisticPace=int(sum(change & (adjusted > truth + 0.25))),
        optimisticDistance=int(sum(change & (gnew > d[:, 6] + 0.5))),
        optimisticLead=int(sum(change & (vnew > d[:, 4] + 0.75))),
        netErrorReductionMps=float(sum(abs(raw - truth) - abs(adjusted - truth))),
    )


def fit(src, out):
    ds = {
        s: np.load(src / f"{s}.npy", allow_pickle=False)
        for s in (8421, 11003, 152003, 152009, 17389, 29443)
    }
    tr = np.concatenate([ds[s] for s in (8421, 11003, 152003, 152009)])
    if any(d.shape[1] != 30 or not np.isfinite(d).all() for d in ds.values()):
        raise ValueError("Incomplete joint labels")
    x = input_matrix(tr)
    g = x[:, 2]
    v = x[:, 1]
    lead = x[:, 0]
    raw = pace(v, g, lead)
    truth = pace(v, tr[:, 6], tr[:, 4])
    cls = (tr[:, 5] == 1) & (tr[:, 4] > lead + 0.8) & (truth > raw + 0.45)
    groups = [(int(r[0]), int(r[1]), int(r[2]), int(r[3] // 300)) for r in tr]
    counts = Counter(groups)
    w = np.array([1 / np.sqrt(counts[k]) for k in groups])
    w /= w.mean()
    pars = dict(
        max_iter=100,
        max_leaf_nodes=9,
        min_samples_leaf=18,
        l2_regularization=2,
        early_stopping=False,
        random_state=23203,
    )
    c = HistGradientBoostingClassifier(**pars).fit(x, cls, sample_weight=w)
    speed = HistGradientBoostingRegressor(loss="quantile", quantile=0.45, **pars).fit(
        x, tr[:, 4], sample_weight=w
    )
    range_error = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.85, **pars
    ).fit(x, np.clip(g - tr[:, 6], -15, 50), sample_weight=w)
    models = (c, speed, range_error)
    report = {
        "source": "paired current bumper clearance and sustained future motion",
        "trainSeeds": [8421, 11003, 152003, 152009],
        "validationSeed": 17389,
        "testSeed": 29443,
        "passed": False,
        "validation": [],
    }

    def safe(z):
        return (
            z["changed"] >= 3
            and z["intervals"] >= 3
            and z["netErrorReductionMps"] > 1.5
            and not any(
                z[k]
                for k in (
                    "stopped",
                    "unsupported",
                    "optimisticPace",
                    "optimisticDistance",
                    "optimisticLead",
                )
            )
        )

    best = None
    for cut in (0.6, 0.75, 0.85, 0.93, 0.97):
        for extra in (0.5, 1.0, 2.0, 3.0):
            z = grade(ds[17389], models, cut, extra)
            report["validation"].append([cut, extra, z])
            if safe(z) and (not best or best[0] < z["netErrorReductionMps"]):
                best = z["netErrorReductionMps"], cut, extra
    out.mkdir(exist_ok=True, parents=True)
    if best:
        _, cut, extra = best
        z = grade(ds[29443], models, cut, extra)
        report.update(selected=[cut, extra], independent=z, passed=safe(z))
        if report["passed"]:
            import joblib

            joblib.dump(models, out / "local-fit.joblib")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "validation"})
    print(
        max(
            (
                (
                    z["changed"],
                    z["optimisticPace"],
                    z["optimisticDistance"],
                    z["optimisticLead"],
                )
                for _, _, z in report["validation"]
            ),
            default=None,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "out"):
        p.add_argument(k, type=Path)
    fit(**vars(p.parse_args()))
