"""Calibrate camera depth motion on velocity labels and audit the released sweeps."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS, collect, grade
from fit_queue_tracking import export
from measure_corridor import SECTIONS, TEACHERS

from drivers.local_vision import optical_approach as model


def pairs(rows):
    for r in rows:
        path = r["match"]
        if path is None:
            continue
        # Remove absolute placement error. Predict the closing component
        # only, using three physical horizons bracketing one second.
        speed = sum((path[i, 1] - path[0, 1]) * 5 / i for i in (4, 5, 6)) / 3
        _, vz, change, _ = r["values"]
        yield change, min(0.0, speed) - vz


def fit(rows):
    x, y = np.asarray(list(pairs(rows))).T
    return float(np.clip(x @ y / (x @ x + 25), 0, 1))


def audit(rows, gain):
    out = grade((r for r in rows if r["values"][3]), gain, model)
    data = list(pairs(rows))
    if data:
        x, y = np.asarray(data).T
        out["rateCalibration"] = {
            "n": len(data),
            "before": float(np.mean(abs(y))),
            "after": float(np.mean(abs(y - gain * x))),
        }
    return out


def run(root, parent, out):
    out.mkdir(exist_ok=True, parents=True)
    groups = {k: list(collect(root, k, False, optical=True)) for k in TEACHERS[:4]}
    pool = [r for rows in groups.values() for r in rows]
    gain = fit(pool)
    folds = {k: audit(rows, fit([r for r in pool if r["seed"] != k])) for k, rows in groups.items()}
    validation = {k: audit(collect_list(root, k, False), gain) for k in TEACHERS[4:]}
    native = {k: audit(collect_list(root, k, True), gain) for k in (11003, *SECTIONS, *DEPTH_SECTIONS)}
    all_reports = [*folds.values(), *validation.values(), *native.values()]
    passed = (
        gain > 0
        and all(
            x.get("rateCalibration") and x["rateCalibration"]["after"] < x["rateCalibration"]["before"]
            for x in [*folds.values(), *validation.values()]
        )
        and not any(x.get("miss") or x.get("unsafe") for x in all_reports)
        and sum(x.get("released", 0) > 0 for x in native.values()) >= 2
        and sum(x.get("matched", 0) * (x.get("before", 0) - x.get("after", 0)) for x in native.values()) > 0
    )
    report = {
        "gain": gain,
        "passed": passed,
        "trainingSeeds": list(groups),
        "folds": folds,
        "validation": validation,
        "native": native,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(passed, gain)
    if passed:
        export(parent, out, gain, module=model, key="gain")


def collect_list(root, k, native):
    return list(collect(root, k, native, optical=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
