"""Recover underestimated lane-return costs at a signal using paired arrival times."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from export_selective_pass import export
from fit_native_pass_slots import learn, vector
from fit_selective_pass import evaluate, ranked, read
from scipy.optimize import brentq
from scipy.special import expit

DECAY = 0.12
WIDTH = 12
CUTOFF = 0.5


def calibrated(rows, prior):
    # Fit the residual only where the original D1 choice is to pass. Rows
    # predicting a through action cannot be altered by this selective head.
    active = [r for r in rows if r[4]["endsNearSignal"] and r[0][np.argmax(r[1])] == r[3]]
    counts = Counter(r[-1] for r in active)
    if len(counts) < 3:
        return prior
    slots = [vector(r, prior) for r in active]
    margin = np.array([v[3] + v[0][:WIDTH] @ prior["beta"] for v in slots])
    dt = np.clip([r[-2] for r in active], -40.0, 40.0)
    confidence = np.clip(np.abs(dt) / 8.0, 0.0, 1.0)
    targets = expit(margin) * (1.0 - confidence) + confidence * expit(dt / 5.0)
    weights = np.array([(1.0 + abs(t) / 10.0) / counts[r[-1]] for r, t in zip(active, dt, strict=True)])
    weights /= weights.sum()

    def gradient(delta):
        return weights @ (expit(margin + delta) - targets) + DECAY * delta

    beta = prior["beta"].copy()
    beta[1] += brentq(gradient, -1.0 / DECAY, 1.0 / DECAY)
    return {**prior, "beta": beta}


def scores(rows, model):
    return evaluate(ranked(rows, model), CUTOFF)


def run(src, parent, out):
    data = read(src, parent)
    rows = data["train"]
    pairs = [[], []]
    for seed in sorted({r[-1] for r in rows}):
        train = [r for r in rows if r[-1] != seed]
        held = [r for r in rows if r[-1] == seed]
        prior = learn(train, DECAY, WIDTH)
        for values, m in zip(pairs, (prior, calibrated(train, prior)), strict=True):
            values.extend(ranked(held, m))
    old, new = [evaluate(v, CUTOFF) for v in pairs]
    base = learn(rows, DECAY, WIDTH)
    model = calibrated(rows, base)
    before = {k: scores(v, base) for k, v in data.items()}
    after = {k: scores(v, model) for k, v in data.items()}
    ok = (
        new["seconds"] > old["seconds"]
        and new["largestLoss"] <= old["largestLoss"]
        and new["seedsWithMaterialGains"] >= old["seedsWithMaterialGains"]
        and all(
            q["seconds"] >= before[k]["seconds"] and q["largestLoss"] <= before[k]["largestLoss"]
            for k, q in after.items()
        )
    )
    report = {
        "crossValidation": new,
        "originalCV": old,
        "scores": after,
        "original": before,
        "signalDelta": float(model["beta"][1] - base["beta"][1]),
        "passed": bool(ok),
    }
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2))
    if ok:
        np.savez_compressed(out.with_suffix(".npz"), cutoff=np.array([CUTOFF]), **model)
        export(src, parent, out)
    print(old, new, report["signalDelta"], ok)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("src", "parent", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
