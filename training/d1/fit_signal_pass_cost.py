"""Estimate return cost when D1 prefers a short-lived lane ending at the next signal."""

import argparse
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from fit_native_pass_slots import grade, read
from safetensors.numpy import save_file

from drivers.local_vision import pass_margin as margin
from drivers.local_vision.maneuver_features import WEIGHTS


def estimate(rows):
    # One soft outcome per independent traffic seed, with one neutral
    # pseudo-count on either side. Five seconds is the parent head's scale.
    samples = defaultdict(list)
    for names, prob, _, option, lane, _, seconds, seed in rows:
        if option == "change_right" and lane["endsNearSignal"] and names[np.argmax(prob)] == option:
            samples[seed].append(1 / (1 + math.exp(-np.clip(seconds / 5, -8, 8))))
    if len(samples) < 3:
        raise ValueError("Insufficient independent pass decisions")
    wins = sum(float(np.mean(v)) for v in samples.values())
    return max(-1.8, min(0.0, math.log((1 + wins) / (1 + len(samples) - wins)))), len(samples)


def score(row, model, parent=None):
    names, p, s, n, lane, h, t, seed = row

    def vote(m):
        out = margin.predict(names, h, s, p, {n: lane}, m)
        assert np.isclose(out.sum(), p.sum()) and (out >= 0).all()
        if "yield" in names:
            assert out[names.index("yield")] == p[names.index("yield")]
        return names[np.argmax(out)]

    before = vote(parent) if parent is not None else names[np.argmax(p)]
    after = vote(model)
    change = int(after == n) - int(before == n)
    return seed, change, change * t


def train(src, parent, out):
    data = read(src, parent)
    rows = data["train"]
    head = parent / WEIGHTS
    baseline = margin.load(parent / margin.FILE, head)
    if {p.name for p in parent.glob("*.safetensors")} - {
        WEIGHTS,
        margin.FILE,
        "moving-flow.safetensors",
        "moving-reserve.safetensors",
    }:
        raise ValueError("Use a selective pass head with optional rolling demand only")

    def fit(rows):
        return {**baseline, "signalCost": np.array([estimate(rows)[0]])}

    checks = []
    for seed in sorted({r[-1] for r in rows}):
        fitted = fit([r for r in rows if r[-1] != seed])
        checks.extend(score(r, fitted, baseline) for r in rows if r[-1] == seed)
    # Only the new term is held out. The frozen parent has already seen the training rows.
    m = fit(rows)
    result = {"fit": estimate(rows), "addedFoldEffect": grade(checks)}
    for split, items in data.items():
        result[split] = {
            "combined": grade(score(r, m) for r in items),
            "increment": grade(score(r, m, baseline) for r in items),
        }
    passed = (
        result["addedFoldEffect"]["seconds"] > 0
        and result["addedFoldEffect"]["largestLoss"] == 0
        and all(result[split]["increment"]["largestLoss"] == 0 for split in data)
        and all(result[split]["combined"]["seconds"] > 0 for split in ("validation", "test"))
    )
    result["passed"] = passed
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(result, indent=2))
    print(result)
    if passed:
        dest = out / "checkpoint"
        dest.mkdir()
        for p in parent.glob("*.safetensors"):
            if p.name != margin.FILE:
                shutil.copy2(p, dest / p.name)
        save_file(
            m,
            dest / margin.FILE,
            metadata={"schema": margin.SCHEMA, "base": hashlib.sha256(head.read_bytes()).hexdigest()},
        )
        restored = margin.load(dest / margin.FILE, dest / WEIGHTS)
        for items in data.values():
            for row in items:
                assert score(row, m) == score(row, restored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "parent", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    train(args.src, args.parent, args.out)
