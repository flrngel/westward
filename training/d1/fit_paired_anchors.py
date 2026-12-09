"""Protect previously demonstrated decisions with their own visual prototypes while learning new paired outcomes."""

import json, os, sys, hashlib
from pathlib import Path
import numpy as np
from scipy.special import log_softmax, softmax
from scipy.optimize import minimize
from fit_brake_advance import extract, encode, keyfor, score, candidate
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.maneuver_features import activations
import argparse


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "corpus",
        "paired",
        "longer",
        "reference",
        "anchors",
        "westward",
        "output",
    ):
        parser.add_argument(name, type=Path)
    return parser.parse_args()


def data(args):
    sys.path.insert(0, str(args.westward))
    from choice import features, records

    labels = {
        (x["seed"], x["section"], x["frame"]): x
        for x in json.load(open(args.paired / "paired-labels.json"))
    }
    long = {
        (x["seed"], x["section"], x["frame"]): x
        for x in json.load(open(args.longer / "paired-labels.json"))
    }
    sets = extract(args.corpus, args.paired)
    for seed, rows in sets.items():
        seen = [
            (seed, r["section"], r["frame"])
            for r in map(json.loads, open(args.paired / f"inputs-{seed}.jsonl"))
            if (seed, r["section"], r["frame"]) in labels
        ]
        assert len(seen) == len(rows)
        for i, k in enumerate(seen):
            if k in long and long[k]["label"] == "yield" and rows[i][4] != "yield":
                r = rows[i]
                rows[i] = (*r[:4], "yield", 0.0, "longer hold")
    d = args.anchors
    prior = {}
    for split in ("train", "validation", "test"):
        prior[split] = [
            (*r[:4], y["label"], 0.0, "reference")
            for r, y in zip(
                features(d / split), records(d / split / "targets.jsonl"), strict=True
            )
        ]
    return sets, prior


def train(rows, anchors, base, weight):
    groups = {}
    for r in [*rows, *anchors]:
        n, h, s, p, y, delta, tag = r
        if len(n) != 2:
            continue
        k = keyfor(n, s)
        prob = base.predict(n, h, s, p)
        u = np.eye(2)[n.index(y)]
        # Fit all original decision anchors directly with their documented label. Preserve the
        # posterior where a label and the current answer disagree on an old example.
        anchor = tag == "reference"
        correct = n[prob.argmax()] == y
        target = (
            (0.7 * u + 0.3 * prob if correct else prob)
            if anchor
            else 0.91 * u + 0.09 * prob
        )
        w = (
            (weight if correct else weight * 0.65)
            if anchor
            else (3.0 if y == "yield" else min(2.2, 1.0 + 0.18 * max(0, delta - 1)))
        )
        groups.setdefault(k, []).append((encode(k, h, s), prob, target, w, not anchor))
    result = {}
    for k, items in groups.items():
        if sum(i[-1] for i in items) < 5:
            continue
        c = np.asarray([i[0] for i in items])
        G = np.asarray([activations(z, c) for z in c])
        logp = np.log(np.maximum(1e-10, [z[1] for z in items]))
        y = np.array([z[2] for z in items])
        w = np.array([z[3] for z in items])

        def obj(flat):
            v = flat.reshape(-1, 2)
            r = G @ v
            l = logp + r
            return -np.sum(w[:, None] * y * log_softmax(l, axis=1)) + 0.145 * np.sum(
                v * r
            ) + 0.003 * np.sum(v * v), (
                G @ (w[:, None] * (softmax(l, axis=1) - y)) + 0.29 * r + 0.006 * v
            ).ravel()

        z = minimize(
            obj,
            np.zeros(2 * len(items)),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 2e-10, "maxiter": 650},
        )
        assert np.isfinite(z.fun) and z.fun < obj(np.zeros(2 * len(items)))[0]
        result[k] = c, z.x.reshape(-1, 2)
    return result


def changes(b, h, rows):
    ch = []
    lost = 0
    for n, e, s, p, y, d, _ in rows:
        a = n[b.predict(n, e, s, p).argmax()]
        z = n[h.predict(n, e, s, p).argmax()]
        if a == y and z != y:
            lost += 1
    return lost


def run(args):
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    sets, old = data(args)
    base = ManeuverAdapter(args.reference)
    val = score(base, sets[17389])
    hist = []
    best = None
    for w in (2.0, 5.0, 10.0):
        add = train(sets[8421], old["train"], base, w)
        for u in (0.2, 0.4, 0.6, 0.8, 1.0):
            p = out / "fit" / f"anchor-{int(w)}-{round(u * 100)}"
            candidate(base, add, u, p)
            h = ManeuverAdapter(p)
            v = score(h, sets[17389])
            lost = changes(base, h, old["validation"])
            hist.append(dict(w=w, mix=u, validation=v, oldLost=lost))
            if (
                v["correct"] < val["correct"] + 5
                or v["unsafeRelease"] > val["unsafeRelease"]
                or v["margin"] < val["margin"] + 7
                or lost
            ):
                continue
            # Prefer the lighter correction when the demonstrated outcomes are tied.
            rank = (v["correct"], -v["unsafeRelease"], round(v["margin"], 2), -u, -w)
            if not best or rank > best[0]:
                best = rank, p
    r = dict(
        train=len(sets[8421]),
        anchors=len(old["train"]),
        priorValidation=val,
        candidates=hist,
        passed=False,
    )
    if best:
        h = ManeuverAdapter(best[1])
        a = score(base, sets[29443])
        b = score(h, sets[29443])
        lost = changes(base, h, old["test"])
        passed = bool(
            b["correct"] >= a["correct"] + 4
            and b["unsafeRelease"] <= a["unsafeRelease"]
            and b["margin"] > a["margin"] + 5
            and not lost
        )
        r.update(
            selected=best[1].name, prior=a, independent=b, oldLost=lost, passed=passed
        )
    (out / "results.json").write_text(json.dumps(r, indent=2))
    print({k: v for k, v in r.items() if k != "candidates"})


if __name__ == "__main__":
    run(arguments())
