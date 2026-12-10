"""Fit D1 multi-horizon motion targets with grouped traffic holdouts and a native maneuver readout."""

import argparse, json, shutil
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from safetensors.numpy import save_file
from demonstration_seeds import splits
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.motion_horizons import (
    MotionHorizons,
    FILE,
    SCALE,
    context,
    costs,
    eligible,
)


def read(d, base):
    sets = {}
    for part, seeds in splits(True).items():
        rows = [json.loads(l) for l in (d / f"{part}.jsonl").open()]
        with np.load(d / f"{part}.npz") as a:
            rr = []
            hs, ps, off = a["h"], a["p"], a["offsets"]
            if len(rows) != len(hs) or len(off) != len(rows) + 1:
                raise ValueError("Incomplete D1 features")
            for i, r in enumerate(rows):
                if r["seed"] not in seeds:
                    raise ValueError("Traffic split overlap")
                n = tuple(r["menu"])
                h = hs[i]
                s = r["state"]
                p = ps[off[i] : off[i + 1]]
                rr.append(
                    (
                        n,
                        h,
                        s,
                        np.asarray(base.predict(n, h, s, p)),
                        np.asarray(r["future"]),
                        r,
                        p,
                    )
                )
            sets[part] = rr
    return sets


def fit_model(rs, depth, leaf):
    hh = np.stack([r[1] / max(1e-8, np.linalg.norm(r[1])) for r in rs]).astype("f8")
    center = hh.mean(0)
    _, _, vt = np.linalg.svd(hh - center, full_matrices=False)
    b = vt[:6].T
    m = dict(
        center=center,
        basis=b,
        spread=np.maximum(0.0001, ((hh - center) @ b).std(0)),
        criteria=np.array([1.0, 0.0]),
    )
    x = np.stack([context(n, h, s, p, m) for n, h, s, p, *_ in rs])
    y = np.stack(
        [
            (
                future
                - max(0.0, s["vehicle"]["wheelSpeedMps"]) * np.array([1, 1, 1, 3, 1, 1])
            )
            / SCALE
            for n, h, s, p, future, *_ in rs
        ]
    )
    sd = np.array([r[5]["seed"] for r in rs])
    tiles = [(r[5]["seed"], r[5]["frame"] // 180) for r in rs]
    freq = Counter(tiles)
    wc = Counter(sd)
    weight = np.array([1 / (np.sqrt(freq[k]) * wc[k[0]]) for k in tiles])
    trees = []
    estimators = []
    for omit in sorted(set(sd)):
        use = sd != omit
        est = ExtraTreesRegressor(
            n_estimators=32,
            max_depth=depth,
            min_samples_leaf=leaf,
            max_features=0.82,
            random_state=int(omit),
            n_jobs=1,
        ).fit(x[use], y[use], sample_weight=weight[use])
        estimators.append(est)
        trees.extend([q.tree_ for q in est.estimators_])
    sh = (len(trees), max(t.node_count for t in trees))
    m.update(
        feature=np.full(sh, -2, "i4"),
        cuts=np.zeros(sh),
        children=np.full((*sh, 2), -1, "i4"),
        values=np.zeros((*sh, 6)),
    )
    for i, t in enumerate(trees):
        n = t.node_count
        m["feature"][i, :n] = t.feature
        m["cuts"][i, :n] = t.threshold
        m["children"][i, :n] = np.stack([t.children_left, t.children_right], axis=1)
        m["values"][i, :n] = t.value[:, :, 0]
    return m


def assess(rs, pr, ys):
    c = Counter()
    sites = set()
    errs = []
    for (n, h, s, p, truth, r, _), pred in zip(rs, ys, strict=True):
        old = int(np.argmax(p))
        new = int(np.argmax(pr.decide(n, s, p, pred)))
        v = s["vehicle"]["wheelSpeedMps"]
        errs.append(abs(pred.mean(axis=0) - truth))
        if new == old:
            continue
        c["changed"] += 1
        sites.add((r["seed"], r["frame"] // 180))
        a, b = n[old], n[new]
        truecost = costs(s, n, truth[None])[0]
        c["motionErrorReductionM"] += float(truecost[old] - truecost[new])
        c["endpointErrorReductionM"] += abs(
            s["feasiblePaths"][a]["inThreeSecondsM"][1] - truth[3]
        ) - abs(s["feasiblePaths"][b]["inThreeSecondsM"][1] - truth[3])
        pairs = [tuple(z) for z in r["verified"]]
        c["preferenceWins"] += int((b, a) in pairs)
        c["preferenceLosses"] += int((a, b) in pairs)
        c["newFalseStart"] += int(
            v < 1
            and truth[2] < 0.5
            and truth[3] < 1.5
            and s["feasiblePaths"][b]["inThreeSecondsM"][1]
            > max(2.0, s["feasiblePaths"][a]["inThreeSecondsM"][1] + 1)
        )
        c["newNeedlessHold"] += int(
            b == "yield" and truth[0] >= v + 0.35 and truth[3] > 3
        )
    return dict(
        **c,
        windows=len(sites),
        meanForecastError=np.mean(errs, axis=0).round(4).tolist(),
    )


def qualified(z):
    return (
        z.get("changed", 0) >= 2
        and z["windows"] >= 2
        and z.get("motionErrorReductionM", 0) > 1
        and z.get("endpointErrorReductionM", 0) > 0
        and z.get("preferenceWins", 0) > z.get("preferenceLosses", 0)
        and not (z.get("newFalseStart", 0) or z.get("newNeedlessHold", 0))
    )


def run(data, reference, out):
    base = ManeuverAdapter(reference)
    sets = read(data, base)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(
        counts={k: len(v) for k, v in sets.items()}, validation=[], passed=False
    )
    best = None
    for depth, leaf in [(6, 5), (10, 3)]:
        m = fit_model(sets["train"], depth, leaf)
        pr = MotionHorizons(model=m)
        ys = [pr.forecasts(n, h, s, p) for n, h, s, p, *_ in sets["validation"]]
        for gap in (0.45, 1.25, 2.5, 4.0):
            for floor in (0.0, 0.5, 1.5):
                m["criteria"] = np.array([gap, floor])
                z = assess(sets["validation"], pr, ys)
                report["validation"].append([depth, leaf, gap, floor, z])
                key = (
                    z.get("preferenceWins", 0) - z.get("preferenceLosses", 0),
                    z.get("motionErrorReductionM", 0),
                    z["windows"],
                )
                if qualified(z) and (best is None or key > best[0]):
                    best = key, [depth, leaf, gap, floor], dict(m)
    if best:
        _, cfg, m = best
        ck = out / "checkpoint"
        ck.mkdir(exist_ok=True)
        for f in reference.glob("*.safetensors"):
            shutil.copyfile(f, ck / f.name)
        save_file({k: np.ascontiguousarray(v) for k, v in m.items()}, ck / FILE)
        re = ManeuverAdapter(ck)
        pr = MotionHorizons(model=m)
        ys = []
        count = 0
        for part, rr in sets.items():
            for n, h, s, p, t, r, raw in rr:
                pred = pr.forecasts(n, h, s, p)
                np.testing.assert_allclose(
                    pr.decide(n, s, p, pred),
                    re.predict(n, h, s, raw),
                    rtol=0,
                    atol=1e-10,
                )
                if part == "test":
                    ys.append(pred)
                count += 1
        z = assess(sets["test"], pr, ys)
        report.update(
            selected=cfg, independent=z, passed=qualified(z), verifiedAfterReload=count
        )
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "reference", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
