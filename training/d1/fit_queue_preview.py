"""Supervise D1 through-path pedal response with integrated wheel speeds and future clearance."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from fit_pacing_residual import (
    DEPTH_SECTIONS,
    EXTRA_EVALUATION,
    SECTIONS,
    paired_sweeps,
)
from fit_queue_tracking import export
from measure_corridor import camera_source

from drivers.local_vision import queue_preview as model
from drivers.local_vision.cruise import following_speed_after_step

TRAIN = (8421, 11003, 152003, 152009)
DEV = (17389, 29443)


def collect(root, seed, native):
    if not native:
        src, _ = camera_source(root, seed, False)
        with gzip.open(src.with_name("teacher-motion.jsonl.gz")) as stream:
            tape = {a["frame"]: a for a in map(json.loads, stream)}
        with gzip.open(src) as stream:
            for y in map(json.loads, stream):
                if y["seed"] != seed or y["pixels"] != tape[y["frame"]]["pixels"]:
                    raise ValueError("Mixed instructor images")
    for obs, scene, label in paired_sweeps(root, seed, native, balanced=True):
        e = model.observation(obs, scene)
        if not e:
            continue
        fr = label["frame"]
        v = label["speed"]
        d = label["meters"]
        u = max(0, min((z - d) / dt for z, dt in zip(label["future"], (0.2, 0.4, 0.6, 1.0), strict=True)))
        bound = (following_speed_after_step(v, d, u, 0.2) - v) / 0.2
        target = None
        if not native:
            arc = tape[fr]["arc"]
            if not arc or len(arc) < 6:
                continue
            target = min(
                bound,
                sum(
                    weight * (arc[i][2] - v) / (0.2 * i + 0.2)
                    for i, weight in ((0, 0.4), (2, 0.3), (4, 0.2), (5, 0.1))
                ),
            )
        yield fr, e, target, bound


def fit(rows):
    x = np.array([e[0] for _, e, _, _ in rows])
    y = np.clip([target - e[1] for _, e, target, _ in rows], -1.2, 1.2)
    wt = np.where(y > 0, 1.3, 1)
    return tuple(np.linalg.solve((x.T * wt) @ x + 5 * np.eye(x.shape[1]), (x.T * wt) @ y).tolist())


def grade(rows, beta):
    events = []
    saved = []
    lost = []
    for f, e, target, bound in rows:
        req = model.propose(e, beta)
        if req is None:
            continue
        cur = e[1]
        if not 0 <= req <= 3.55:
            raise ValueError("Invalid proposed pedal demand")
        if req > cur and req > bound:
            lost.append(f)
        if target is not None:
            saved.append(abs(cur - target) - abs(req - target))
        events.append((f, cur, req))
    return {
        "samples": len(rows),
        "changed": len(events),
        "raised": sum(b > a for _, a, b in events),
        "shortfalls": lost,
        "saved": sum(saved),
        "events": events,
    }


def train(root, parent, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = {k: list(collect(root, k, False)) for k in (*TRAIN, *DEV)}

    def learn(skip=None):
        return fit([r for k in TRAIN if k != skip for r in rows[k]])

    weights = learn()
    cv = {k: grade(rows[k], learn(k)) for k in TRAIN}
    dev = {k: grade(rows[k], weights) for k in DEV}
    native = {
        k: grade(list(collect(root, k, True)), weights)
        for k in (11003, *SECTIONS, *DEPTH_SECTIONS, *EXTRA_EVALUATION)
    }
    ok = all(v["saved"] > 0 for v in (*cv.values(), *dev.values())) and not any(
        v["shortfalls"] for v in (*cv.values(), *dev.values(), *native.values())
    )
    report = {"passed": ok, "cv": cv, "development": dev, "native": native}
    (out / "report.json").write_text(json.dumps(report, indent=2) + chr(10))
    if ok:
        export(parent, out, weights, module=model, key="beta")
    print(ok, [sum(v["changed"] for v in p.values()) for p in [cv, dev, native]], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "out"):
        p.add_argument(k, type=Path)
    train(**vars(p.parse_args()))
