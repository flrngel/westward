"""Calibrate how far, if at all, a distant lead vehicle's swept rear edge was underestimated."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from fit_windshield_expansion import forest
from drivers.local_vision.oncoming import estimate


def load(src, seed):
    with np.load(src / f"{seed}.npz", allow_pickle=False) as a:
        x, e, loc, ids = [a[k] for k in ("X", "Y", "loc", "ids")]
    # No correction for the first 0.8 s. Compare to every supported time after
    # that, including the ramp, in the original physical exposure coordinate frame.
    ramp = np.clip((np.arange(16) / 5 - 0.8) / 0.8, 0, 1)
    valid = ramp > 0
    y = (e[:, valid] / ramp[valid]).min(axis=1)
    return x, y, loc, ids


def supported(x):
    v = x[:, 0]
    return (
        (v >= 2)
        & (x[:, -1] > (3 + 0.8 * v + v * v / 8.5 + 2))
        & (x[:, -1] < 65)
        & (abs(x[:, -5]) < 2.5)
        & (x[:, 4] < 22)
        & (abs(x[:, -3]) < 2)
        & (x[:, 6] < 5)
        & (x[:, 9] >= 0.59)
        & (x[:, 16] < 0.21)
    )


def metric(data, est, margin):
    x, y, loc, ids = data
    increase = np.minimum(4, np.maximum(0, est - margin))
    study = supported(x) & (increase >= 0.5)
    use = study & (loc[:, 3] > 0)
    excess = increase - y
    return dict(
        observed=len(x),
        supported=int(supported(x).sum()),
        hypothetical=int(study.sum()),
        allOvershoots=int(((excess > 0.4) & study).sum()),
        denials=int(use.sum()),
        denialActors=len(set(zip(loc[use, 0], ids[use]))),
        unsupportedDenials=int(((excess > 0.4) & use).sum()),
        medianGainM=float(np.median(increase[use])) if use.any() else 0,
        minimumStudyReserveM=float((-excess[study]).min()) if study.any() else None,
        minimumReserveM=float((-excess[use]).min()) if use.any() else None,
    )


def run(src, out, reserve_body=False):
    out.mkdir(parents=True, exist_ok=True)
    data = {
        k: load(src, s)
        for k, s in [("train", 8421), ("validation", 17389), ("test", 29443)]
    }
    x, y, loc, ids = data["train"]
    cs = Counter(zip(loc[:, 0], ids))
    weights = [
        (1 + 2 * int(k > 0)) / np.sqrt(cs[s, i])
        for s, i, k in zip(loc[:, 0], ids, loc[:, 3])
    ]
    reports = []
    best = None
    for quantile in (0.06, 0.17):
        m = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=150,
            max_leaf_nodes=16,
            min_samples_leaf=16,
            learning_rate=0.075,
            l2_regularization=1,
            early_stopping=False,
            random_state=212013,
        ).fit(x, np.clip(y, -80, 65), sample_weight=weights)
        pred = {k: m.predict(data[k][0]) for k in ("train", "validation")}
        for margin in (0.8, 2, 4, 6, 8, 11):
            z = {k: metric(data[k], pred[k], margin) for k in pred}
            reports.append(dict(quantile=quantile, margin=margin, **z))
            if not all(
                q["denialActors"] >= 2
                and not q["unsupportedDenials"]
                and not q["allOvershoots"]
                and (not reserve_body or q["minimumStudyReserveM"] >= 2.33)
                for q in z.values()
            ):
                continue
            key = (z["validation"]["denials"], z["validation"]["medianGainM"])
            if best is None or key > best[0]:
                best = key, m, quantile, margin
    receipt = {
        "calibrationReserveM": 2.33 if reserve_body else None,
        "fits": reports,
        "selected": None,
        "passed": False,
    }
    if best:
        _, m, q, margin = best
        packed = forest(m)
        pred = m.predict(data["test"][0])
        np.testing.assert_allclose(
            pred, [estimate(packed, x.tolist()) for x in data["test"][0]], atol=1e-6
        )
        grade = metric(data["test"], pred, margin)
        receipt.update(
            selected=[q, margin],
            independent=grade,
            passed=grade["denialActors"] >= 2
            and not grade["unsupportedDenials"]
            and not grade["allOvershoots"],
        )
        if receipt["passed"]:
            (out / "calibration.json").write_text(
                json.dumps(dict(forest=packed, margin=margin))
            )
    (out / "report.json").write_text(json.dumps(receipt, indent=2))
    print({k: v for k, v in receipt.items() if k != "fits"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--reserve-body",
        action="store_true",
        help="Require a half ego length of residual clearance throughout calibration",
    )
    run(**vars(p.parse_args()))
