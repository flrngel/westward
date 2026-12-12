"""Calibrate D1 following commands on independent swept physical rear-clearance clocks."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS
from fit_queue_tracking import export
from measure_corridor import SECTIONS, TEACHERS, camera_source

from drivers.local_vision import pacing_residual as model
from drivers.local_vision.cruise import following_speed_after_step, following_target
from drivers.local_vision.trajectory_planner import pedal_acceleration


def samples(root, seed, native):
    if seed == 61583 or seed not in ((11003, *SECTIONS, *DEPTH_SECTIONS) if native else TEACHERS):
        raise ValueError("Unregistered traffic")
    src = (
        (root / DEPTH_SECTIONS[seed]).with_suffix(".jsonl")
        if seed in DEPTH_SECTIONS
        else camera_source(root, seed, native)[0]
    )
    folder = (
        root
        / ("round524" if seed in DEPTH_SECTIONS else "round415" if seed in SECTIONS else "round414")
        / "labels"
    )
    name = ("native-" if native else "instructor-") + str(seed)
    manifest = json.loads((folder / (name + ".json")).read_text())
    if native:
        with src.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
    else:
        m = json.loads((src.parent / "complete.json").read_text())
        digest = m["source"]
        with gzip.open(src) as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != m["cameraArchive"]["sha256"]:
                raise ValueError("Changed camera tape")
    if manifest["source"] != digest or manifest["seed"] != seed:
        raise ValueError("Wrong physical labels")
    with gzip.open(folder / (name + ".jsonl.gz")) as f:
        truth = {r["frame"]: r for r in map(json.loads, f)}
    if len(truth) != manifest["labeled"]:
        raise ValueError("Incomplete labels")
    with src.open() if native else gzip.open(src) as f:
        for y in map(json.loads, f):
            fr = y["observationFrame" if native else "frame"]
            if fr not in truth:
                continue
            obs = y["observation"]
            data = model.features(obs, y["roadScene" if native else "scene"])
            if data is None:
                continue
            t = truth[fr]
            _x, v, _old, _acc, _, _ = data
            if t["raw"] != obs["vision"]["frontGapM"] or v != t["speed"]:
                raise ValueError("Wrong exposure")
            # Minimum measured rate over a second, including a cut-in
            # becoming the first body on the original ego swept arc.
            d = t["meters"]
            u = max(0.0, min((z - d) / dt for z, dt in zip(t["future"], (0.2, 0.4, 0.6, 1.0), strict=True)))
            safe = following_speed_after_step(v, d, u, 0.2)
            goal = following_target(t["cap"], v, u, d)
            desired = max(-3.2, min(pedal_acceleration(v, goal), (safe - v) / 0.2))
            yield data, desired, safe, fr


def fit(rows):
    x = np.array([d[0] for d, *_ in rows])
    y = np.array([goal - pedal_acceleration(d[1], d[2]) for d, goal, *_ in rows])
    return tuple(np.linalg.solve(x.T @ x + 800 * np.eye(x.shape[1]), x.T @ y).tolist())


def grade(rows, beta):
    error = jerk = 0.0
    changed = []
    violations = 0
    for d, goal, safe, fr in rows:
        target = model.proposal(d, beta)
        if target is None:
            continue
        _, v, old, acc, _, cap = d
        a, b = pedal_acceleration(v, old), pedal_acceleration(v, target)
        if not (a < b <= acc + 1e-6 and target <= cap and a * b >= 0):
            raise ValueError("Outside pedal envelope")
        error += (a - goal) ** 2 - (b - goal) ** 2
        jerk += abs(a - acc) - abs(b - acc)
        violations += int(v + 0.2 * a <= safe < v + 0.2 * b)
        changed.append(fr)
    return {
        "n": len(rows),
        "changed": len(changed),
        "first": changed[0] if changed else None,
        "addedShortfalls": violations,
        "squaredErrorSaved": error,
        "pedalJumpSaved": jerk,
    }


def run(root, parent, out):
    out.mkdir(exist_ok=True, parents=True)
    groups = {
        str(k) + ("n" if n else "t"): list(samples(root, k, n))
        for k, n in [
            *((k, False) for k in TEACHERS),
            *((k, True) for k in (11003, *SECTIONS, *DEPTH_SECTIONS)),
        ]
    }
    train = [str(k) + "t" for k in TEACHERS[:4]] + ["11003n", "481091n"]

    def combine(keys):
        return [r for k in keys for r in groups[k]]

    beta = fit(combine(train))
    folds = {k: grade(groups[k], fit(combine([j for j in train if j != k]))) for k in train}
    scores = {k: grade(v, beta) for k, v in groups.items()}
    held = [v for k, v in scores.items() if k not in train]
    ok = (
        all(
            sum(v["squaredErrorSaved"] for v in group) > 0 and not any(v["addedShortfalls"] for v in group)
            for group in [folds.values(), scores.values(), held]
        )
        and sum(x["changed"] for x in held) > 12
    )
    report = {"passed": ok, "train": train, "scores": scores, "folds": folds}
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        ok,
        [
            (
                sum(r["changed"] for r in g),
                sum(r["addedShortfalls"] for r in g),
                sum(r["squaredErrorSaved"] for r in g),
            )
            for g in (folds.values(), scores.values(), held)
        ],
    )
    if ok:
        export(parent, out, beta, module=model, key="beta")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
