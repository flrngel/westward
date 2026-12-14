"""Post-train the first pedal step on paired instructor wheel motion and camera context."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS
from fit_pacing_residual import EXTRA_EVALUATION, paired_sweeps
from fit_queue_tracking import export
from measure_corridor import SECTIONS, TEACHERS, camera_source

from drivers.local_vision import brake_onset as model
from drivers.local_vision.cruise import following_speed_after_step, following_target
from drivers.local_vision.trajectory_planner import pedal_acceleration


def samples(root, k, native):
    tape = {}
    if not native:
        src, _ = camera_source(root, k, False)
        with gzip.open(src.parent / "teacher-motion.jsonl.gz") as f:
            tape = {r["frame"]: r for r in map(json.loads, f)}
    for packet, scene, t in paired_sweeps(root, k, native, balanced=True):
        if native and scene["selected"] != "proceed":
            continue
        features = model.features(packet, scene)
        if features is None:
            continue
        fr = t["frame"]
        v = t["speed"]
        d = t["meters"]
        u = max(0, min((z - d) / dt for z, dt in zip(t["future"], (0.2, 0.4, 0.6, 1.0), strict=True)))
        safe = following_speed_after_step(v, d, u, 0.2)
        if native:
            target = max(
                -3.2, min(pedal_acceleration(v, following_target(t["cap"], v, u, d)), (safe - v) / 0.2)
            )
        else:
            arc = tape[fr]["arc"]
            if len(arc) < 3:
                raise ValueError("Incomplete instructor motion")
            target = max(-3.2, min(3.55, (arc[0][2] - v) / 0.2, (arc[2][2] - v) / 0.6))
        yield fr, features, d, safe, target


def fit(rows):
    x, y = map(
        np.asarray,
        zip(*[(e[0], np.clip(target - e[2], -3, 3.2)) for _, e, _, _, target in rows], strict=True),
    )
    return tuple(np.linalg.solve(x.T @ x + 6 * np.eye(x.shape[1]), x.T @ y).tolist())


def grade(rows, w):
    n = shortfall = critical = 0
    error = 0.0
    changes = []
    for fr, e, d, safe, target in rows:
        n += 1
        offer = model.proposal(e, w)
        if offer is None:
            continue
        _, v, cur, *_ = e
        alt = pedal_acceleration(v, offer)
        new = v + 0.2 * alt
        if not cur < alt <= -0.85:
            raise ValueError("Brake sign or demand changed")
        # Reserve one more full exposure after this command, then brake for
        # a stationary car. Independently test the measured moving-actor limit.
        critical += int(2.7 + 0.2 * v + 0.2 * new + new * new / 10.4 > d)
        shortfall += int(v + 0.2 * cur <= safe < new)
        error += (target - cur) ** 2 - (target - alt) ** 2
        changes.append(fr)
    return {
        "n": n,
        "changes": changes,
        "stationaryShortfalls": critical,
        "newShortfalls": shortfall,
        "errorSaved": error,
    }


def run(root, parent, out):
    out.mkdir(exist_ok=True, parents=True)
    train = {k: list(samples(root, k, False)) for k in TEACHERS[:4]}

    def weights(omit=None):
        return fit([r for k, v in train.items() if k != omit for r in v])

    w = weights()
    folds = {k: grade(t, weights(k)) for k, t in train.items()}
    holdout = {k: grade(samples(root, k, False), w) for k in TEACHERS[4:]}
    native = {
        k: grade(samples(root, k, True), weights(k) if k in train else w)
        for k in (11003, *SECTIONS, *DEPTH_SECTIONS, *EXTRA_EVALUATION)
    }

    def check(rows):
        return (
            sum(len(x["changes"]) for x in rows.values()) >= 3
            and sum(x["errorSaved"] for x in rows.values()) > 0
            and not any(x["stationaryShortfalls"] or x["newShortfalls"] for x in rows.values())
        )

    independent = {k: v for k, v in native.items() if k not in train}
    passed = all(check(t) for t in (folds, holdout, native, independent))
    report = {"passed": passed, "weights": w, "folds": folds, "instructors": holdout, "native": native}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if passed:
        export(parent, out, w, module=model, key="beta")
    print(
        passed,
        [
            (
                sum(len(y["changes"]) for y in x.values()),
                sum(y["newShortfalls"] + y["stationaryShortfalls"] for y in x.values()),
                round(sum(y["errorSaved"] for y in x.values()), 2),
            )
            for x in (folds, holdout, native, independent)
        ],
    )
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if not run(args.root, args.parent, args.out):
        raise SystemExit(1)
