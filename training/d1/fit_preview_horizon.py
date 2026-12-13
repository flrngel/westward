"""Calibrate persistence of the wheel and gyro prediction against independent motion."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_tracking_preview import (
    TEACHERS,
    WEIGHTS,
    collect,
    export,
    grade,
    lc,
    measure,
    train,
)


def terms(data, model):
    rows = []
    for lane, bus, points, _ in data:
        estimate = lc.regularize(lane, model, bus)
        for i, _, target, base, _ in points:
            rows.append((lane[i][1] / bus["wheelSpeedMps"], target, base, estimate[i][0] - base))
    return np.array(rows).T


def learn(groups, base):
    beta = base + train(groups)
    cols = [terms(rows, beta) for rows in groups]

    def cost(timing):
        values = []
        for horizon, target, old, step in cols:
            decay = np.clip(1 - (horizon - timing[0] * 4) / (4 * timing[1]), 0, 1)
            delta = abs(old + step * decay - target) - abs(old - target)
            # Penalize a large extra miss on a bend more than an equally
            # sized improvement on a straight stretch.
            values.append(np.mean(delta + 4 * np.maximum(0, delta - 0.02)))
        return np.mean(values)

    timing = min(((a / 40, b / 40) for a in (2, 3, 4, 5, 6, 7, 8) for b in (2, 4, 6, 8, 10, 12)), key=cost)
    return beta + timing


def fit(root, parent, out):
    base = lc.load(parent / lc.FILE, parent / WEIGHTS)
    if len(base) != 4:
        raise ValueError("Expected a four-parameter lane fit")
    data = {s: measure(collect(root, s, with_vehicle=True, include_straight=True), base) for s in TEACHERS}
    report = {}
    for s, rows in data.items():
        gain = learn([data[t] for t in TEACHERS[:4] if s != t], base)
        before = grade(rows, base)
        after = grade(rows, gain)
        loss = []
        for model in (gain[:8], gain):
            _, target, old, step = terms(rows, model)
            loss.append(int(np.sum(abs(old + step - target) > abs(old - target) + 0.030001)))
        report[s] = {
            "n": len(rows),
            "gain": gain,
            "before": before.tolist(),
            "after": after.tolist(),
            "largeMisses": loss,
            "passed": len(rows) > 40 and bool(np.all(after < before)) and loss[1] < 0.8 * loss[0],
        }
        print(s, np.round(gain[8:], 3), np.round(before, 3), np.round(after, 3), loss, report[s]["passed"])
    out.mkdir(exist_ok=True, parents=True)
    passed = all(q["passed"] for q in report.values())
    gain = learn([data[t] for t in TEACHERS[:4]], base)
    if passed:
        export(parent, out, gain, module=lc, key="gain")
    (out / "report.json").write_text(
        json.dumps({"passed": passed, "gain": gain, "scores": report}, indent=2)
    )
    print(passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "out"):
        p.add_argument(arg, type=Path)
    fit(**vars(p.parse_args()))
