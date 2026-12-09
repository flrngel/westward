"""Fit the time for one complete cross-lane shift on matched independent physical trials."""

import json, argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog


def rows(folder, seed):
    cases = []
    for p in sorted(folder.glob(f"{seed}-*.json")):
        v = json.loads(p.read_text())
        m = v["shift"]
        end = m.get("settleAt")
        if (
            not end
            or m["frames"] != 780
            or not 2.4 <= end["sideTravel"] <= 4.3
            or m["red"]
            or m["off"]
            or m["contacts"]
            or m["collisions"]
            or m["disabled"]
        ):
            continue
        cases.append((v["job"]["speed"], end["sideTravel"], end["t"]))
    return np.array(cases, dtype=float)


def design(a):
    return np.column_stack((np.ones(len(a)), a[:, 1] / np.maximum(2, a[:, 0])))


def fit(folder, out):
    # At low speeds a fixed lateral displacement takes longer. Fit pinball
    # loss with nonnegative coefficients. Higher quantiles are conservative.
    a = rows(folder, 8421)
    v = rows(folder, 17389)
    q = rows(folder, 29443)
    if min(map(len, (a, v, q))) < 9:
        raise ValueError("Insufficient complete shifts")
    X = design(a)
    I = np.eye(len(a))
    cand = []
    for tau in (0.65, 0.8, 0.9):
        c = np.r_[0.0, 0.0, np.repeat(tau, len(a)), np.repeat(1 - tau, len(a))]
        res = linprog(
            c,
            A_eq=np.column_stack((X, I, -I)),
            b_eq=a[:, 2],
            bounds=(0, None),
            method="highs",
        )
        if not res.success:
            raise ValueError(res.message)
        w = res.x[:2]
        pred = design(v) @ w
        # Time error is assessed over complete observed shifts, not the route test.
        cand.append(
            (
                float(
                    np.mean(
                        np.maximum(v[:, 2] - pred, 0) * 0.8
                        + np.maximum(pred - v[:, 2], 0) * 0.2
                    )
                ),
                tau,
                w,
            )
        )
    _, tau, w = min(cand, key=lambda t: t[0])

    def metrics(d):
        pred = design(d) @ w
        return dict(
            observed=len(d),
            meanSeconds=float(d[:, 2].mean()),
            medianErrorSeconds=float(np.median(np.abs(d[:, 2] - pred))),
            coverage=float(np.mean(d[:, 2] <= pred + 0.01)),
        )

    v = dict(
        schema=1,
        interceptSeconds=float(w[0]),
        widthOverSpeed=float(w[1]),
        quantile=tau,
        train=metrics(a),
        validation=metrics(v),
        unseen=metrics(q),
    )
    out.write_text(json.dumps(v, indent=2) + "\n")
    print(v)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("physical", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    fit(a.physical, a.report)
