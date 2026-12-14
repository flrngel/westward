"""Fit depth rate persistence from physical vehicle displacement on non-scoring traffic."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS, collect, grade
from fit_queue_tracking import export
from measure_corridor import SECTIONS, TEACHERS

from drivers.local_vision import depth_rate


def fit(rows):
    pairs = []
    for r in rows:
        target = r["match"]
        if target is None:
            continue
        # Fit only the negative component. A forward velocity label must
        # not turn an approaching actor into a departing actor.
        vz = r["values"][1]
        for i in (4, 5, 7, 10, 15):
            measured = min(0.0, target[i, 1] - target[0, 1])
            pairs.append((-vz * i / 5, measured - vz * i / 5))
    x, y = np.asarray(pairs).T
    # Prior of four matched tracks at typical depth rate with no correction.
    return float(np.clip((x @ y) / (x @ x + 20 * np.median(x * x)), 0, 1))


def train(root, parent, out):
    out.mkdir(exist_ok=True, parents=True)
    train_rows = {k: list(collect(root, k, False, depth=True)) for k in TEACHERS[:4]}
    pool = [r for rows in train_rows.values() for r in rows]
    gain = fit(pool)
    folds = {
        k: grade(rows, fit([r for r in pool if r["seed"] != k]), depth_rate)
        for k, rows in train_rows.items()
    }

    def assess(k, native):
        return grade(collect(root, k, native, depth=True), gain, depth_rate)

    validation = {k: assess(k, False) for k in TEACHERS[4:]}
    replay = {k: assess(k, True) for k in (11003, *SECTIONS, *DEPTH_SECTIONS)}
    passed = (
        0 < gain <= 1
        and all(
            s.get("matched") and s["after"] < s["before"] for s in [*folds.values(), *validation.values()]
        )
        and not any(
            s.get("miss") or s.get("unsafe")
            for s in [*folds.values(), *validation.values(), *replay.values()]
        )
        and sum(int(s.get("released", 0) > 0) for s in replay.values()) >= 2
    )
    if passed:
        export(parent, out, gain, module=depth_rate, key="decay")
    report = {
        "gain": gain,
        "metric": "two-second displacement error in meters",
        "folds": folds,
        "validation": validation,
        "replay": replay,
        "passed": passed,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))
