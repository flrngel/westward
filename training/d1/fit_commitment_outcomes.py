"""Fit a physical outcome estimate for proposed changes to a native D1 decision."""

import argparse
import collections
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from extract_fresh_choices import extract
from fit_commute_preferences import SAFETY, cohort
from fit_short_preference import anchor_sets
from safetensors.numpy import save_file
from sklearn.ensemble import ExtraTreesRegressor

from drivers.local_vision.commitment_outcomes import FILE, SCHEMA, CommitmentOutcomes
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.short_preference import FILE as RESIDUAL
from drivers.local_vision.short_preference import physical


def logits(p):
    return np.log(max(1e-8, p[1]) / max(1e-8, p[0]))


def get(rr, base, m):
    x = []
    out = []
    for n, h, s, p, y, (seed, sec, fr) in rr:
        h = np.asarray(h, "f4")
        m0 = m.short.data
        a = base.predict(n, h, s, p)
        b = m.predict(n, h, s, p)
        la = logits(a)
        u = h / max(1e-8, np.linalg.norm(h))
        v = (u - m0["hiddenMean"]) @ m0["basis"]
        x.append(np.r_[v, physical(n, s), np.clip(la, -9, 9)])
        val = y.get("continuedGainM")
        bad = y["reason"] in SAFETY
        out.append(
            {
                "prior": int(np.argmax(a)),
                "candidate": int(np.argmax(b)),
                "danger": bad,
                "incident": y["reason"] in ("incident", "continuation incident"),
                "payoff": np.clip(val, -20, 20) if val is not None and not bad else 0,
                "known": val is not None,
                "label": int(y["label"] != n[0]),
                "seed": seed,
                "group": (seed, sec),
                "anchor": seed == 0,
            }
        )
    return np.asarray(x, dtype="f4"), out


def capture(sub, base, m, model):
    X, r = get(sub, base, m)
    return model.predict(X), r


def score(obs, threshold):
    pred, rows = obs
    result = {}
    prob, minpay, minprob = threshold
    for r, (risk, value, win) in zip(rows, pred, strict=True):
        a = r["prior"]
        b = r["candidate"]
        q = a
        if a != b and (
            (b == 1 and risk <= prob and value >= minpay and win >= minprob)
            or (b == 0 and (risk > prob or value < 0) and win <= 1 - minprob)
        ):
            q = b
        s = "anchors" if r["anchor"] else cohort(r["seed"])
        d = result.setdefault(
            s,
            {
                "n": 0,
                "newDanger": 0,
                "newIncident": 0,
                "anchorLoss": 0,
                "changes": 0,
                "correctDelta": 0,
                "meters": 0.0,
                "gains": 0,
            },
        )
        d["n"] += 1
        if a != q:
            d["newDanger"] += int(r["danger"] and q)
            d["newIncident"] += int(r["incident"] and q)
            d["changes"] += 1
            d["anchorLoss"] += int(r["anchor"] and a == r["label"])
            d["correctDelta"] += int(q == r["label"]) - int(a == r["label"])
            d["meters"] += (q - a) * r["payoff"]
            d["gains"] += int((q - a) * r["payoff"] > 0.55)
    return result


def rank(s, anch):
    if anch["anchors"]["anchorLoss"] or any(
        v["newDanger"] or v["meters"] < -0.25 or v["correctDelta"] < 0
        for v in s.values()
    ):
        return
    t = sum(v["meters"] for v in s.values())
    n = sum(v["gains"] for v in s.values())
    if t >= 2.0 and n >= 2:
        return min(v["meters"] for v in s.values()), t, n


def export(model, bundle, criteria):
    trees = [e.tree_ for e in model.estimators_]
    nodes = max(t.node_count for t in trees)
    arrays = {
        key: np.zeros((len(trees), nodes), dtype=typ)
        for key, typ in [
            ("left", "i4"),
            ("right", "i4"),
            ("feature", "i4"),
            ("threshold", "f8"),
        ]
    }
    arrays["value"] = np.zeros((len(trees), nodes, 3), "f8")
    for i, t in enumerate(trees):
        sl = (i, slice(t.node_count))
        for k, v in [
            ("left", t.children_left),
            ("right", t.children_right),
            ("feature", t.feature),
            ("threshold", t.threshold),
            ("value", t.value[:, :, 0]),
        ]:
            arrays[k][sl] = v
    arrays["criteria"] = np.asarray(criteria, "f8")
    arrays["depth"] = np.array([max(t.max_depth for t in trees)], "i4")
    save_file(
        arrays,
        bundle / FILE,
        metadata={
            "schema": SCHEMA,
            "residual": hashlib.sha256((bundle / RESIDUAL).read_bytes()).hexdigest(),
        },
    )


def train(corpus, dataset, anchors, westward, reference, candidate, out, loops=()):
    out.mkdir(parents=True, exist_ok=True)
    if (reference / "maneuver-head.safetensors").read_bytes() != (
        candidate / "maneuver-head.safetensors"
    ).read_bytes():
        raise ValueError("Different native reference networks")
    base = ManeuverAdapter(reference)
    m = ManeuverAdapter(candidate)
    rr = extract(corpus, dataset)
    source_counts = {"original": {k: len(v) for k, v in rr.items()}}
    for i, (media, labels) in enumerate(loops):
        extra = extract(media, labels)
        occupied = {row[-1][0] for sub in rr.values() for row in sub}
        if any(row[-1][0] in occupied for sub in extra.values() for row in sub):
            raise ValueError("Overlapping traffic seeds in additional camera trials")
        source_counts[f"additional{i}"] = {k: len(v) for k, v in extra.items()}
        rr = {k: [*rr[k], *extra[k]] for k in rr}
    anchor = anchor_sets(anchors, westward)
    sets = [{r[-1][0] for r in rr[k]} for k in ("train", "validation", "test")]
    if any(
        61583 in ss or any(ss & other for other in sets[j + 1 :])
        for j, ss in enumerate(sets)
    ):
        raise ValueError("Traffic seed leakage")
    x, rows = get(rr["train"], base, m)
    labs = np.array([[r["danger"], r["payoff"], r["label"]] for r in rows])
    seeds = collections.Counter(r["seed"] for r in rows)
    if 61583 in seeds:
        raise ValueError("Evaluation contamination")
    model = ExtraTreesRegressor(
        n_estimators=96,
        max_features=0.6,
        max_depth=7,
        min_samples_leaf=4,
        random_state=9501,
        n_jobs=1,
    ).fit(
        x, labs, sample_weight=[len(rows) / len(seeds) / seeds[r["seed"]] for r in rows]
    )
    val = capture(rr["validation"], base, m, model)
    an = capture(anchor["validation"], base, m, model)
    best = None
    log = []
    for risk in (0.008, 0.025, 0.06, 0.12):
        for gain in (0.3, 1.0, 2.5):
            for pp in (0.5, 0.62, 0.75):
                st = (risk, gain, pp)
                s = score(val, st)
                a = score(an, st)
                rs = rank(s, a)
                log.append({"config": st, "scores": s, "anchors": a})
                if rs is not None and (best is None or rs > best[0]):
                    best = rs, st, s, a
    res = {
        "samples": len(rows),
        "sources": source_counts,
        "trainSeeds": sorted(seeds),
        "validationSearch": log,
        "passed": False,
    }
    if best:
        _, st, s, a = best
        ev = score(capture(rr["test"], base, m, model), st)
        ea = score(capture(anchor["test"], base, m, model), st)
        res.update(
            selected=st,
            validation=s,
            independent=ev,
            independentAnchors=ea,
            passed=rank(ev, ea) is not None,
        )
        if res["passed"]:
            bundle = out / "checkpoint"
            bundle.mkdir(exist_ok=True)
            for name in ("maneuver-head.safetensors", RESIDUAL):
                shutil.copy2(candidate / name, bundle / name)
            export(model, bundle, st)
            loaded = CommitmentOutcomes(bundle, bundle / RESIDUAL)
            for split in ("validation", "test"):
                X, _samples = get(rr[split], base, m)
                observed = np.stack([loaded.estimate(v) for v in X])
                if not np.allclose(observed, model.predict(X), rtol=0, atol=1e-10):
                    raise ValueError("Forest export changed a measured outcome")
            native = ManeuverAdapter(bundle)
            count = 0
            for split in ("validation", "test"):
                z, records = capture(rr[split], base, m, model)
                pr, ga, co = st
                for sample, record, (risk, value, win) in zip(
                    rr[split], records, z, strict=True
                ):
                    n, h, state, p, *_ = sample
                    a = record["prior"]
                    b = record["candidate"]
                    want = a
                    if (
                        a == b
                        or (b == 1 and risk <= pr and value >= ga and win >= co)
                        or (b == 0 and (risk > pr or value < 0) and win <= 1 - co)
                    ):
                        want = b
                    if np.argmax(native.predict(n, h, state, p)) != want:
                        raise ValueError(
                            "The checkpoint did not reproduce the trained decision"
                        )
                    count += 1
            res["reloadVerified"] = count
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "corpus",
        "dataset",
        "anchors",
        "westward",
        "reference",
        "candidate",
        "out",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--loop", dest="loops", action="append", type=Path, nargs=2, default=[]
    )
    result = train(**vars(parser.parse_args()))
    print({k: v for k, v in result.items() if k != "validationSearch"})
