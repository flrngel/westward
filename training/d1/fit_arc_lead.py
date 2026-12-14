"""Learn the range correction for a vehicle across the tangent of a winding road."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS
from fit_pacing_residual import EXTRA_EVALUATION, paired_sweeps
from fit_queue_tracking import export
from measure_corridor import SECTIONS, TEACHERS

from drivers.local_vision import arc_lead
from drivers.local_vision.cruise import following_speed_after_step
from drivers.local_vision.trajectory_planner import pedal_acceleration


def extract(root, seed, native):
    for packet, scene, t in paired_sweeps(root, seed, native, balanced=True):
        reading = arc_lead.scene_evidence(packet, scene)
        if reading is None:
            continue
        # Measure every road user, including new occupants up to a second
        # later. A missing obstacle is censored at 30 m.
        true = min(t["meters"], *t["future"])
        yield (
            reading,
            true,
            t["frame"],
            scene["plans"][1]["targetMps"],
            packet["vision"]["closingMps"],
            arc_lead.eligible(packet, scene),
        )


def fit(rows):
    # Include rejected camera shapes in the geometric calibration. Only
    # the checked and already feasible paths can use the result.
    x, y = map(
        np.asarray,
        zip(*[(x, max(-4.0, min(d, b) - g)) for (x, b, g, _, _), d, *_ in rows if b > g], strict=True),
    )
    return tuple(np.linalg.solve(x.T @ x + 3 * np.eye(x.shape[1]), x.T @ y).tolist())


def grade(rows, weights):
    changes = []
    for reading, d, fr, old, closing, eligible in rows:
        if not eligible:
            continue
        change = arc_lead.proposal(weights, reading, old, closing)
        if change is None:
            continue
        target, info = change
        v = reading[3]
        new = pedal_acceleration(v, target)
        margin = following_speed_after_step(v, d, 0.0, 0.2) - v - 0.2 * new
        if new > -0.85 + 1.0e-6:
            raise ValueError("Lost braking demand")
        changes.append(
            {
                "frame": fr,
                "measuredMarginMps": margin,
                "distanceMarginM": d - info["staticArcGapM"],
                "reductionMps2": new - pedal_acceleration(v, old),
            }
        )
    return {
        "n": len(rows),
        "changed": len(changes),
        "shortfalls": sum(t["measuredMarginMps"] < 0 for t in changes),
        "overestimates": sum(t["distanceMarginM"] < 0 for t in changes),
        "changes": changes,
    }


def run(root, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    train = {k: list(extract(root, k, False)) for k in TEACHERS[:4]}
    instructors = {k: list(rows) for k, rows in train.items()}
    beta = fit([r for t in train.values() for r in t])
    validation = {}
    for k in TEACHERS[4:]:
        validation[str(k) + "t"] = grade(list(extract(root, k, False)), beta)
    for k in (11003, *SECTIONS, *DEPTH_SECTIONS, *EXTRA_EVALUATION):
        pile = list(extract(root, k, True))
        if k in train:
            train[k].extend(pile)
        else:
            validation[str(k) + "n"] = grade(pile, beta)
    # The native 11003 drive shares traffic with one instructor and is
    # tested with that entire seed excluded. Only instructor rows fit.
    folds = {
        str(k): grade(rows, fit([r for j in TEACHERS[:4] if j != k for r in instructors[j]]))
        for k, rows in train.items()
    }

    def clean(grades):
        return all(not (g["shortfalls"] or g["overestimates"]) for g in grades.values())

    passed = (
        clean(folds)
        and clean(validation)
        and sum(g["changed"] for g in folds.values()) >= 10
        and sum(g["changed"] > 0 for g in validation.values()) >= 2
    )
    report = {
        "passed": passed,
        "weights": beta,
        "train": {k: len(v) for k, v in instructors.items()},
        "leftOutTraffic": folds,
        "independent": validation,
    }
    if passed:
        export(parent, out, beta, module=arc_lead, key="beta")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "passed": passed,
                **{
                    k: [g["changed"], g["shortfalls"], g["overestimates"]]
                    for k, g in {**folds, **validation}.items()
                    if g["changed"]
                },
            }
        )
    )
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if not run(args.root, args.parent, args.out):
        raise SystemExit(1)
