"""Fit and reload a shared D1 short-action head using measured physical outcomes."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from drivers.local_vision.maneuver_head import ManeuverAdapter, WEIGHTS
from drivers.local_vision.short_preference import FILE, SCHEMA, applies, physical
from extract_fresh_choices import extract


def anchor_sets(folder, westward):
    sys.path.insert(0, str(westward))
    from choice import features, records

    return {
        k: [
            (
                tuple(n),
                h,
                s,
                p,
                dict(label=y["label"], reason="reference", weight=1.0),
                (0, 0, i),
            )
            for i, ((n, h, s, p, *_), y) in enumerate(
                zip(
                    features(folder / k),
                    records(folder / k / "targets.jsonl"),
                    strict=True,
                )
            )
            if applies(n)
        ]
        for k in ("train", "validation", "test")
    }


def prepare(rr, base):
    out = []
    for n, h, s, p, y, loc in rr:
        if not applies(n):
            continue
        h = np.asarray(h, "f8")
        prob = np.asarray(base.predict(n, h, s, p))
        prior = float(np.log(max(1e-8, prob[1]) / max(1e-8, prob[0])))
        out.append((h / max(1e-8, np.linalg.norm(h)), physical(n, s), prior, y, loc))
    return out


def projection(prep):
    h = np.stack([r[0] for r in prep])
    hm = h.mean(0)
    h = h - hm
    if len(h) < 4:
        raise ValueError("Not enough visual decisions")
    _, _, vv = np.linalg.svd(h, full_matrices=False)
    return hm, vv[: min(14, len(vv) - 1)].T


def matrix(rr, hm, basis):
    return np.stack(
        [np.r_[(h - hm) @ basis, v, np.clip(p, -9, 9)] for h, v, p, _, _ in rr]
    )


def grade(base, head, rr):
    hits = unsafe = incident = advanced = 0
    gross = 0.0
    raw_progress = 0.0
    local = 0.0
    old_losses = 0
    by_episode = {}
    for n, h, s, p, y, (seed, sec, _) in rr:
        if not applies(n):
            continue
        before = n[np.argmax(base.predict(n, h, s, p))]
        a = n[np.argmax(head.predict(n, h, s, p))]
        ok = a == y["label"]
        hits += int(ok)
        old_losses += int(not ok and before == y["label"])
        unsafe += int(
            a != "yield"
            and y["reason"] in ("incident", "continuation incident", "clearance")
        )
        incident += int(
            a != "yield" and y["reason"] in ("incident", "continuation incident")
        )
        if a != "yield":
            advanced += 1
            val = y.get("continuedGainM")
            if val is not None:
                c = float(np.clip(val, -20, 20))
                raw_progress += c
                # A later gain cannot reward an action that already hit something or
                # violated the measured clearance during its mandatory braking fallback.
                if y["reason"] not in ("incident", "continuation incident", "clearance"):
                    gross += c
                    by_episode[seed, sec] = by_episode.get((seed, sec), 0) + c
            if y["label"] != "yield":
                local += min(5.0, y.get("shortAdvanceM", 0.0))
    return dict(
        n=len(rr),
        correct=hits,
        unsafeRelease=unsafe,
        incidentRelease=incident,
        advanced=advanced,
        clippedContinuationMeters=round(gross, 3),
        rawClippedContinuationMeters=round(raw_progress, 3),
        shortMeters=round(local, 3),
        referenceLosses=old_losses,
    )


def fit(prep, anchors, seed, decay, hold_weight):
    hm, basis = projection(prep)
    X = matrix(prep, hm, basis)
    mean = X.mean(0)
    scale = np.maximum(0.18, X.std(0))
    scale[: basis.shape[1]] = np.maximum(1e-3, X[:, : basis.shape[1]].std(0))
    # Group near-duplicate exposures before weighting the training loss.
    counts = {}
    for *_, loc in prep:
        k = (*loc[:2], loc[2] // 240)
        counts[k] = counts.get(k, 0) + 1
    allrows = prep + anchors
    X = np.clip((matrix(allrows, hm, basis) - mean) / scale, -4, 4)
    pri = np.array([r[2] for r in allrows])
    y = []
    w = []
    for _, _, lp, t, (s, section, frame) in allrows:
        ref = t["reason"] == "reference"
        prior = expit(lp)
        y.append(prior if ref else 0.94 * (t["label"] != "yield") + 0.06 * prior)
        w.append(
            2.8
            if ref
            else t["weight"]
            * (hold_weight if t["label"] == "yield" else 1.0)
            / np.sqrt(counts[(s, section, frame // 240)])
        )
    w = np.array(w)
    y = np.array(y)
    d = X.shape[1]
    units = 14
    rng = np.random.default_rng(seed)
    size = d * units

    def unpack(v):
        return (
            v[:size].reshape(d, units),
            v[size : size + units],
            v[size + units : -1],
            v[-1],
        )

    def objective(theta):
        A, b, c, k = unpack(theta)
        g = np.tanh(X @ A + b)
        v = pri + g @ c + k
        loss = (
            np.sum(w * (np.logaddexp(0, v) - y * v))
            + decay * (np.sum(A * A) + c @ c)
            + 0.085 * (b @ b + k * k)
        )
        delta = w * (expit(v) - y)
        dg = delta[:, None] * c * (1 - g * g)
        return loss, np.r_[
            (X.T @ dg + 2 * decay * A).ravel(),
            dg.sum(0) + 0.17 * b,
            g.T @ delta + 2 * decay * c,
            delta.sum() + 0.17 * k,
        ]

    init = np.r_[
        rng.normal(0, 0.25 / np.sqrt(d), size),
        np.zeros(units),
        rng.normal(0, 0.06, units),
        0.0,
    ]
    solution = minimize(
        objective,
        init,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=430, ftol=3e-10),
    )
    if not np.isfinite(solution.fun) or solution.fun > objective(init)[0]:
        raise ValueError("Failed to fit finite preference weights")
    A, b, c, k = unpack(solution.x)
    return dict(
        hiddenMean=hm,
        basis=basis,
        mean=mean,
        scale=scale,
        w=A,
        b=b,
        output=c,
        offset=np.array([k]),
    )


def save(path, base, m, mix):
    path.mkdir(parents=True, exist_ok=True)
    src = base / WEIGHTS
    shutil.copyfile(src, path / WEIGHTS)
    arrays = {k: mx.array(v, dtype=mx.float32) for k, v in dict(**m, mix=[mix]).items()}
    mx.save_safetensors(
        str(path / FILE),
        arrays,
        metadata=dict(schema=SCHEMA, base=hashlib.sha256(src.read_bytes()).hexdigest()),
    )


def run(sets, anchors, reference, out):
    out.mkdir(exist_ok=True, parents=True)
    base = ManeuverAdapter(reference)
    prep, ap = [prepare(r, base) for r in (sets["train"], anchors["train"])]
    val = grade(base, base, sets["validation"])
    hist = []
    best = None
    for decay in (0.45, 1.8):
        for hold in (1.5, 3.5):
            model = fit(prep, ap, 365, decay, hold)
            for mix in (0.28, 0.48, 0.70, 1.0):
                p = (
                    out
                    / "fit"
                    / f"short-{round(decay * 100)}-{round(hold * 10)}-{round(mix * 100)}"
                )
                save(p, reference, model, mix)
                h = ManeuverAdapter(p)
                v = grade(base, h, sets["validation"])
                old = grade(base, h, anchors["validation"])["referenceLosses"]
                hist.append(dict(candidate=p.name, scores=v, oldLosses=old))
                if (
                    old
                    or v["unsafeRelease"] > val["unsafeRelease"]
                    or v["incidentRelease"] > val["incidentRelease"]
                ):
                    continue
                if (
                    v["correct"] < val["correct"] + 1
                    or v["clippedContinuationMeters"]
                    < val["clippedContinuationMeters"] - 1
                ):
                    continue
                if v["shortMeters"] < val["shortMeters"] - 2.5:
                    continue
                rank = (
                    v["correct"] - v["unsafeRelease"],
                    v["clippedContinuationMeters"],
                    v["shortMeters"],
                    -mix,
                )
                if best is None or rank > best[0]:
                    best = rank, p
    res = dict(
        schema="westward.short-preference-score.v2",
        training=len(prep),
        anchors=len(ap),
        referenceValidation=val,
        candidates=hist,
        passed=False,
    )
    if best:
        h = ManeuverAdapter(best[1])
        a = grade(base, base, sets["test"])
        b = grade(base, h, sets["test"])
        lost = grade(base, h, anchors["test"])["referenceLosses"]
        res.update(
            selected=best[1].name,
            referenceIndependent=a,
            independent=b,
            oldLosses=lost,
            passed=bool(
                not lost
                and b["unsafeRelease"] <= a["unsafeRelease"]
                and b["incidentRelease"] <= a["incidentRelease"]
                and b["correct"] >= a["correct"] + 1
                and b["clippedContinuationMeters"] >= a["clippedContinuationMeters"] - 1
            ),
        )
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "dataset", "reference", "anchors", "westward", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    r = run(
        extract(args.corpus, args.dataset),
        anchor_sets(args.anchors, args.westward),
        args.reference,
        args.output,
    )
    print({k: v for k, v in r.items() if k != "candidates"})
