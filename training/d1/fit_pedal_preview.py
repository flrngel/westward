"""Fit positive throttle tracking error against two subsequent instructor wheel intervals."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS, SECTIONS, TEACHERS, paired_tape
from fit_queue_tracking import export
from measure_corridor import sweep

from drivers.local_vision import pedal_preview as model
from drivers.local_vision import trailing_response
from drivers.local_vision.maneuver_features import WEIGHTS


def collect(root, seed, native, reference):
    src, frames = paired_tape(root, seed, native)
    if not native:
        with gzip.open(src.parent / "teacher-motion.jsonl.gz") as stream:
            teacher = {item["frame"]: item for item in map(json.loads, stream)}
    with src.open() if native else gzip.open(src) as stream:
        for y in map(json.loads, stream):
            s = y["roadScene" if native else "scene"]
            f = y["observationFrame" if native else "frame"]
            if (
                f not in frames
                or f + 60 not in frames
                or (native and s["selected"] != s["plans"][1]["name"])
            ):
                continue
            q = y["observation"]
            e = model.reading(q, s, reference=reference)
            if not e or sweep(s["plans"][1]["path"]) is None:
                continue
            target = None
            if not native:
                tr = teacher[f]
                if tr["pixels"] != y["pixels"] or y["seed"] != seed:
                    raise ValueError("Unpaired instructor sequence")
                arc = tr["arc"]
                if len(arc) < 3:
                    continue
                v = q["vehicle"]["wheelSpeedMps"]
                target = min(3.55, max(0.0, min((arc[0][2] - v) / 0.2, (arc[2][2] - v) / 0.6)))
            yield f, e, target


def fit(rows):
    x = np.asarray([e[0] for _, e, _ in rows])
    y = np.asarray([target - e[1] for _, e, target in rows])
    return tuple(np.linalg.solve(x.T @ x + 4 * np.eye(model.SIZE), x.T @ y).tolist())


def grade(rows, beta):
    changed = []
    errors = []
    for f, e, target in rows:
        gain = model.correction(e, beta)
        if gain is None:
            continue
        changed.append(f)
        new = e[2] * gain
        if not 0 < new < e[1] or new < e[1] - 0.85001:
            raise ValueError("Outside positive demand interval")
        if target is not None:
            errors.append(abs(e[1] - target) - abs(new - target))
    return {
        "n": len(rows),
        "changes": len(changed),
        "first": changed[:4],
        "errorReduction": sum(errors) if errors else None,
    }


def train(root, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    ref = trailing_response.load(parent / trailing_response.FILE, parent / WEIGHTS)
    if not isinstance(ref, tuple) or len(ref) != 6:
        raise ValueError("Need a fitted continuous trailing response")
    teachers = {s: list(collect(root, s, False, ref)) for s in TEACHERS}
    (out / "teachers.json").write_text(json.dumps(teachers))

    def learn(skip=None):
        return fit([r for s in TEACHERS[:4] if s != skip for r in teachers[s]])

    cv = {s: grade(teachers[s], learn(s)) for s in TEACHERS[:4]}
    beta = learn()
    held = {s: grade(teachers[s], beta) for s in TEACHERS[4:]}
    native = {
        s: grade(list(collect(root, s, True, ref)), beta) for s in (11003, *SECTIONS, *DEPTH_SECTIONS)
    }
    ok = (
        all((x["errorReduction"] or 0) > 0 for x in [*cv.values(), *held.values()])
        and native[11003]["changes"] > 100
    )
    if ok:
        export(parent, out, beta, module=model, key="beta")
    report = {"passed": ok, "beta": beta, "cv": cv, "held": held, "native": native}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(ok, cv, held, native[11003], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "out"):
        parser.add_argument(k, type=Path)
    train(**vars(parser.parse_args()))
