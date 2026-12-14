"""Fit the registered camera socket model and verify it on separate traffic seeds."""

import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import sys

o = Path(sys.argv[1])


def load(seed):
    d = np.load(o / f"plates-{seed}.npz")
    c = json.load(open(o / f"cases-{seed}.json"))
    return d["x"], d["y"], d["m"], c


def score(z, c, y, m, cut):
    accepted = {}
    for k, f in enumerate(z):
        if f >= cut and -1.0 <= c[m[k]][4] <= 40:
            if m[k] not in accepted or z[accepted[m[k]]] < f:
                accepted[m[k]] = k
    added = []
    wrong = []
    neg = 0
    for ci, k in accepted.items():
        s, t, phase, was, dist = c[ci]
        if phase != "green":
            neg += 1
        if was in ("red", "amber", "green"):
            continue
        if phase != "green" or not y[k]:
            wrong.append((s, t, phase, round(dist)))
            continue
        added.append((s, t, dist))
    return dict(
        extra=len(added),
        close=sum(d < 25 for _, _, d in added),
        sites=len(set(s for s, _, _ in added)),
        wrong=len(wrong),
        anyNonGreen=neg,
        errs=wrong[:3],
    )


t, y, m, c = load(8421)
v, u, vm, vc = load(17389)
hs = []
best = None
mode = "linear"
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=0.4, class_weight="balanced", max_iter=240, random_state=681),
)
model.fit(t, y)
p = model.predict_proba(v)[:, 1]
pr = model.predict_proba(t)[:, 1]
for cut in (0.55, 0.68, 0.79, 0.86, 0.92, 0.96, 0.985, 0.997):
    sc = score(p, vc, u, vm, cut)
    tr = score(pr, c, y, m, cut)
    hs.append((mode, cut, sc, tr))
    if (
        sc["wrong"]
        or tr["wrong"]
        or sc["anyNonGreen"]
        or tr["anyNonGreen"]
        or sc["sites"] < 2
        or sc["close"] < 3
    ):
        continue
    rank = (sc["close"], sc["extra"], mode == "linear", cut)
    if best is None or rank > best[0]:
        best = rank, mode, cut, model, sc
res = dict(training=int(len(y)), validation=hs, passed=False)
if best:
    _, mode, cut, model, val = best
    x, a, ids, cc = load(29443)
    sc = score(model.predict_proba(x)[:, 1], cc, a, ids, cut)
    res.update(
        mode=mode,
        cut=cut,
        validationSelected=val,
        independent=sc,
        passed=bool(
            not sc["wrong"]
            and not sc["anyNonGreen"]
            and sc["sites"] >= 2
            and sc["close"] >= 3
        ),
    )
    if res["passed"]:
        norm, reg = model.steps[0][1], model.steps[1][1]
        d = dict(
            mode=mode,
            mean=norm.mean_.tolist(),
            scale=norm.scale_.tolist(),
            weight=reg.coef_[0].tolist(),
            bias=float(reg.intercept_[0]),
            cut=cut,
        )
        (o / "cross-lens-signal.json").write_text(json.dumps(d, separators=(",", ":")))
(o / "results.json").write_text(json.dumps(res, indent=2))
print({k: v for k, v in res.items() if k != "validation"})
print(sorted(hs, key=lambda q: (q[2]["wrong"], -q[2]["close"], -q[2]["extra"]))[:2])
