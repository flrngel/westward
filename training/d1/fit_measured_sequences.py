"""Fit D1's camera answer slot to maneuver pairs distinguished over seven actual camera updates."""

import argparse
from collections import Counter
import json, shutil
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from safetensors.numpy import save_file
from demonstration_seeds import splits
from demonstrated_choices import extract
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.sequence_preference import (
    eligible,
    features,
    FILE,
    SequencePreference,
)
from teacher_queue_returns import sha


def grade(rs, m):
    c = Counter()
    for n, h, s, p, t, loc, raw in rs:
        i = n[int(np.argmax(p))]
        j = n[int(np.argmax(m.predict(n, h, s, p)))]
        if i == j:
            continue
        c["changed"] += 1
        if j in t.get("unsafeReleaseNames", ()):
            c["newUnsafeReleases"] += 1
        d = {(a, b): v for a, b, v in t["pairs"]}
        if (j, i) in d:
            c["wins"] += 1
            c["weightedGain"] += d[j, i]
        elif (i, j) in d:
            c["losses"] += 1
            c["weightedGain"] -= d[i, j]
        else:
            c["unmeasured"] += 1
        adv = (
            s["feasiblePaths"][j]["inThreeSecondsM"][1]
            - s["feasiblePaths"][i]["inThreeSecondsM"][1]
        )
        if t["fromRest"] and t["futureTravelM"] < 0.55 and adv > 1:
            c["newFalseStarts"] += 1
        if (
            t["futureTravelM"] > 2.5
            and j == "yield"
            and i != "yield"
            and t["nextSpeedMps"] >= s["vehicle"]["wheelSpeedMps"] - 0.12
            and (j, i) not in d
        ):
            c["newHolds"] += 1
    return dict(c)


def good(q):
    return (
        q.get("wins", 0) > q.get("losses", 0)
        and q.get("weightedGain", 0) > 0.75
        and not (
            q.get("newFalseStarts") or q.get("newHolds") or q.get("newUnsafeReleases")
        )
    )


def run(archive, data, parent, out, long_returns=False):
    out.mkdir(parents=True, exist_ok=True)
    groups = extract(archive, data)
    base = ManeuverAdapter(parent)
    for k, rs in groups.items():
        use = []
        for n, h, s, p, t, loc in rs:
            if (
                loc[0] not in splits(True)[k]
                or not eligible(n)
                or not (
                    (
                        t.get("returnSeconds") == 180
                        and t.get("commitmentTicks") == [2, 8]
                    )
                    if long_returns
                    else t.get("ticks") == 7
                )
                or not t["pairs"]
            ):
                raise ValueError("Wrong split or motion target")
            use.append((n, h, s, base.predict(n, h, s, p), t, loc, p))
        groups[k] = use
    rr = groups["train"]
    if long_returns:
        kinds = Counter(a == "yield" for row in rr for a, _, _ in row[4]["pairs"])
        if len(kinds) < 2:
            (out / "report.json").write_text(
                json.dumps(
                    dict(
                        passed=False,
                        reason="The matched training returns do not distinguish both safer holds and faster releases",
                        signedTraining=dict(kinds),
                    )
                )
            )
            return
    if len(set(r[5][0] for r in rr)) != 4:
        raise ValueError("Missing a training commute")
    hs = np.stack([h / max(1e-9, np.linalg.norm(h)) for _, h, *_ in rr]).astype("f8")
    center = hs.mean(0)
    _, _, vt = np.linalg.svd(hs - center, full_matrices=False)
    basis = vt[:5].T
    m = dict(
        center=center,
        basis=basis,
        spread=np.maximum(0.0001, ((hs - center) @ basis).std(0)),
    )
    fx = [
        np.stack([features(n, h, s, v, m) for n, v in zip(ns, p, strict=True)])
        for ns, h, s, p, *_ in rr
    ]
    stack = np.vstack(fx)
    m.update(mean=stack.mean(0), scale=np.maximum(0.01, stack.std(0)))
    xx = []
    odds = []
    importance = []
    ss = []
    cl = Counter((r[5][0], r[5][2] // 360) for r in rr)
    for (ns, h, s, p, t, loc, raw), x in zip(rr, fx, strict=True):
        x = np.clip((x - m["mean"]) / m["scale"], -5, 5)
        for a, b, delta in t["pairs"]:
            i, j = ns.index(a), ns.index(b)
            xx.append(x[i] - x[j])
            odds.append(np.log(max(1e-9, p[i]) / max(1e-9, p[j])))
            importance.append(
                min(3.0, delta) / len(t["pairs"]) / np.sqrt(cl[loc[0], loc[2] // 360])
            )
            ss.append(loc[0])
    xx, odds, importance, ss = map(np.asarray, (xx, odds, importance, ss))
    rep = dict(
        cases={k: len(v) for k, v in groups.items()},
        trainingPairs=len(xx),
        objective="paired-180-second-returns"
        if long_returns
        else "sustained-actuator-imitation",
        passed=False,
        validation=[],
    )
    best = None
    for reg in (0.12, 0.45, 1.3):
        committee = []
        for omit in sorted(set(ss)):
            use = ss != omit
            x = xx[use]
            b = odds[use]
            wt = importance[use].copy()
            # The four routes contribute equal loss mass regardless of queue duration.
            for eid in set(ss[use]):
                mask = ss[use] == eid
                wt[mask] /= wt[mask].sum()
            wt /= wt.sum()

            def fn(w):
                z = x @ w + b
                return float(
                    np.sum(wt * np.logaddexp(0, -z)) + 0.5 * reg * (w @ w)
                ), reg * w - x.T @ (wt * expit(-z))

            opt = minimize(
                fn,
                np.zeros(x.shape[1]),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 180},
            )
            if not opt.success:
                raise ValueError(opt.message)
            committee.append(opt.x)
        for strength in (0.5, 1.0, 1.6):
            for margin in (0.05, 0.35, 0.7):
                a = {
                    k: np.ascontiguousarray(v, dtype="f8")
                    for k, v in dict(
                        **m, w=committee, strength=[strength], margin=[margin]
                    ).items()
                }
                val = grade(groups["validation"], SequencePreference(params=a))
                rep["validation"].append([reg, strength, margin, val])
                key = (
                    val.get("weightedGain", 0),
                    val.get("wins", 0) - val.get("losses", 0),
                    -val.get("unmeasured", 0),
                    -strength,
                )
                if good(val) and (best is None or key > best[0]):
                    best = key, a, (reg, strength, margin)
    if best:
        _, a, hyper = best
        ck = out / "checkpoint"
        ck.mkdir(exist_ok=True)
        for f in parent.glob("*.safetensors"):
            shutil.copyfile(f, ck / f.name)
        save_file(
            a,
            str(ck / FILE),
            metadata=dict(
                scheme="actual-actuator-sequence-v1",
                objective=rep["objective"],
                parent=sha(parent / WEIGHTS),
            ),
        )
        loaded = ManeuverAdapter(ck)
        model = SequencePreference(params=a)
        for rs in groups.values():
            for n, h, s, p, t, l, raw in rs:
                np.testing.assert_allclose(
                    loaded.predict(n, h, s, raw),
                    model.predict(n, h, s, p),
                    rtol=0,
                    atol=1e-9,
                )
        test = grade(groups["test"], loaded.sequence)
        rep.update(
            selected=hyper,
            independent=test,
            passed=good(test),
            verifiedAfterReload=sum(map(len, groups.values())),
        )
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print(rep["cases"], rep["passed"], rep.get("independent", {}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "data", "parent", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--long-returns", action="store_true")
    run(**vars(p.parse_args()))
