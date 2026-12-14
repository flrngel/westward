"""Fit a soft imitation distribution over current camera maneuvers and a separate abstention."""

import argparse, json, shutil
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from safetensors.numpy import save_file
from demonstrated_choices import extract
from demonstration_seeds import splits
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.supported_motion import FILE, SupportedMotion, design, rows
from teacher_queue_returns import sha


def target(ns, t):
    e = np.array([t["errors"][n] for n in ns])
    if not np.isfinite(e).all() or (e.min() <= 1) != t["supported"]:
        raise ValueError(
            "Camera maneuver support contradicts the physical measurements"
        )
    y = np.zeros(len(e) + 1)
    if not t["supported"]:
        y[0] = 1
    else:
        y[1:] = np.exp(-3.0 * np.minimum(e - e.min(), 20.0))
        y /= y.sum()
    return y


def assess(group, model):
    r = dict(
        changed=0,
        wins=0,
        losses=0,
        unmatchedChanges=0,
        unsafeStarts=0,
        newHolds=0,
        totalGain=0.0,
        supportBrier=0.0,
        supported=0,
    )
    for n, h, s, p, t, loc, raw in group:
        r["supported"] += int(t["supported"])
        z = model.assess(n, h, s, p)
        r["supportBrier"] += (float(np.mean(1 - z[:, 0])) - t["supported"]) ** 2 / len(
            group
        )
        i = n[int(np.argmax(p))]
        j = n[int(np.argmax(model.predict(n, h, s, p)))]
        if i == j:
            continue
        r["changed"] += 1
        gain = t["errors"][i] - t["errors"][j]
        extra = (
            s["feasiblePaths"][j]["inThreeSecondsM"][1]
            - s["feasiblePaths"][i]["inThreeSecondsM"][1]
        )
        r["unsafeStarts"] += int(
            t["fromRest"] and t["futureTravelM"] < 0.55 and extra > 1
        )
        r["newHolds"] += int(t["futureTravelM"] > 2.5 and j == "yield" and gain < 0)
        if not t["supported"]:
            r["unmatchedChanges"] += 1
            continue
        r["wins"] += int(gain > 0.15)
        r["losses"] += int(gain < -0.15)
        r["totalGain"] += float(np.clip(gain, -3, 3))
    return r


def good(q):
    return (
        q["wins"] >= 2
        and q["wins"] > q["losses"]
        and q["totalGain"] > 0.75
        and q["unmatchedChanges"] <= q["wins"] // 3
        and not q["unsafeStarts"]
        and not q["newHolds"]
    )


def run(archive, data, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    gs = extract(archive, data)
    base = ManeuverAdapter(parent)
    for k, group in gs.items():
        if {r[5][0] for r in group} != set(splits(True)[k]):
            raise ValueError("No empty, crossed or scored traffic splits allowed")
        gs[k] = [
            (n, h, s, base.predict(n, h, s, p), t, loc, p)
            for n, h, s, p, t, loc in group
        ]
    train = gs["train"]
    h = np.stack([r[1] / max(np.linalg.norm(r[1]), 1e-10) for r in train]).astype("f8")
    c = h.mean(0)
    _, _, vt = np.linalg.svd(h - c, full_matrices=False)
    m = dict(
        center=c, basis=vt[:5].T, spread=np.maximum(0.0001, ((h - c) @ vt[:5].T).std(0))
    )
    xx = [rows(n, h, s, p, m) for n, h, s, p, *_ in train]
    a = np.vstack(xx)
    m.update(mean=a.mean(0), scale=np.maximum(0.015, a.std(0)))
    feats = [design(v, m) for v in xx]
    # Variable menus use one local denominator per real decision.
    cuts = np.r_[0, np.cumsum([len(x) + 1 for x in feats])]
    x = np.vstack([np.vstack([np.zeros(x.shape[1]), x]) for x in feats])
    ids = np.repeat(np.arange(len(train)), np.diff(cuts))
    ys = np.concatenate([target(r[0], r[4]) for r in train])
    seeds = np.array([r[5][0] for r in train])
    best = None
    rep = dict(cases={k: len(v) for k, v in gs.items()}, passed=False, validation=[])
    for reg in (0.04, 0.18, 0.65):
        committee = []
        for omit in sorted(set(seeds)):
            wt = np.zeros(len(train))
            for val in sorted(set(seeds) - {omit}):
                idx = seeds == val
                wt[idx] = 1 / (3 * sum(idx))

            def loss(w):
                z = x @ w
                high = np.maximum.reduceat(z, cuts[:-1])
                ex = np.exp(z - high[ids])
                norm = np.add.reduceat(ex, cuts[:-1])
                prob = ex / norm[ids]
                logr = z - high[ids] - np.log(norm[ids])
                pen = np.r_[0.0, w[1:]]
                return -np.sum(wt[ids] * ys * logr) + 0.5 * reg * (pen @ pen), x.T @ (
                    wt[ids] * (prob - ys)
                ) + reg * pen

            opt = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
            if not opt.success:
                raise ValueError(opt.message)
            committee.append(opt.x)
        for support in (0.55, 0.75, 0.88):
            for strength in (0.65, 1.25, 2.0):
                params = {
                    k: np.ascontiguousarray(v, dtype="f8")
                    for k, v in dict(
                        **m,
                        w=committee,
                        minSupport=[support],
                        strength=[strength],
                        margin=[0.12],
                    ).items()
                }
                q = assess(gs["validation"], SupportedMotion(params=params))
                rep["validation"].append([reg, support, strength, q])
                score = (
                    q["totalGain"] - q["unmatchedChanges"],
                    q["wins"] - q["losses"],
                    -q["supportBrier"],
                    support,
                )
                if good(q) and (best is None or score > best[0]):
                    best = score, params, (reg, support, strength)
    if best:
        _, params, hyper = best
        ck = out / "checkpoint"
        ck.mkdir(exist_ok=True)
        for f in parent.glob("*.safetensors"):
            shutil.copyfile(f, ck / f.name)
        save_file(
            params,
            str(ck / FILE),
            metadata=dict(
                scheme="observed-wheel-support-v1", parent=sha(parent / WEIGHTS)
            ),
        )
        loaded = ManeuverAdapter(ck)
        direct = SupportedMotion(params=params)
        for group in gs.values():
            for n, h, s, p, t, loc, raw in group:
                np.testing.assert_allclose(
                    loaded.predict(n, h, s, raw),
                    direct.predict(n, h, s, p),
                    atol=1e-9,
                    rtol=0,
                )
        q = assess(gs["test"], loaded.supported)
        rep.update(
            passed=good(q),
            independent=q,
            selected=hyper,
            verifiedAfterReload=sum(map(len, gs.values())),
        )
    (out / "report.json").write_text(json.dumps(rep, indent=2, allow_nan=False))
    print(rep["cases"], rep["passed"], rep.get("independent"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "data", "parent", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
