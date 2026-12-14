"""Learn minimum swept separation for parallel traffic using independent camera and wheel tapes."""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS, SECTIONS, paired_tape
from fit_queue_tracking import export
from label_body_motion import transform

from drivers.local_vision import parallel_clearance as model
from drivers.local_vision.trajectory_planner import forecast_intersection


def margin(p, frames, f, *, ticks=15):
    # Matched .2 s traffic exposures and interpolated ego path.
    t = np.arange(1, ticks + 1) * 0.2
    ts, x, z = np.array([[0.0, 0.0, 0.0], *p["timed"]]).T
    x, z = np.interp(t, ts, x), np.interp(t, ts, z)
    heading = np.arctan2(np.gradient(x), np.maximum(0.001, np.gradient(z)))
    obs = frames[f][0]
    boxes = []
    idx = []
    for i in range(ticks):
        for a in frames[f + 12 * (i + 1)][1].values():
            if (a[2] - obs[0]) ** 2 + (a[3] - obs[1]) ** 2 > (z[i] + 25) ** 2:
                continue
            b = transform(a, obs)
            if abs(b[0] - x[i]) > 16 or abs(b[1] - z[i]) > 16:
                continue
            boxes.append(b)
            idx.append(i)
    if not boxes:
        return 10.0
    boxes = np.array(boxes)
    x = x[idx]
    z = z[idx]
    h = heading[idx]
    q = boxes[:, 2]
    d = boxes[:, :2] - np.stack([x, z], axis=1)
    u = np.stack([np.sin(h), np.cos(h)], axis=1)
    v = np.stack([u[:, 1], -u[:, 0]], axis=1)
    a = np.stack([np.sin(q), np.cos(q)], axis=1)
    b = np.stack([a[:, 1], -a[:, 0]], axis=1)

    def dot(o, p):
        return np.abs((o * p).sum(axis=1))

    def gap(n):
        return (
            dot(d, n)
            - 2.33 * dot(u, n)
            - 0.99 * dot(v, n)
            - boxes[:, 3] / 2 * dot(b, n)
            - boxes[:, 4] / 2 * dot(a, n)
        )

    return round(float(np.maximum.reduce([gap(n) for n in (u, v, a, b)]).min()), 4)


TRAIN = ((8421, False), (152003, False), (152009, False), (503033, True), (507013, True))
DEVELOPMENT = (
    (11003, True),
    (17389, False),
    (29443, False),
    *((k, True) for k in (*SECTIONS, *DEPTH_SECTIONS) if (k, True) not in TRAIN),
)


def path_for(p):
    last = (0.0, 0.0, 0.0, 0.0)
    path = []
    for t, x, z in p["timed"]:
        heading = math.atan2(x - last[1], max(0.001, z - last[2]))
        last = (t, x, z, heading)
        path.append(last)
    return path


def collect(root, seed, native):
    src, frames = paired_tape(root, seed, native)
    with src.open() if native else gzip.open(src) as stream:
        for y in map(json.loads, stream):
            s = y["roadScene" if native else "scene"]
            f = y["observationFrame" if native else "frame"]
            p = s["plans"][1]
            o = y["observation"]
            h = o["surround"]["cornerHazard"]
            v = o["vehicle"]["wheelSpeedMps"]
            if (
                v < 1.5
                or p["name"] != "proceed"
                or f not in frames
                or f + 180 not in frames
                or s["crosswalk"]
                or (s.get("junction") and abs(s["junction"]["distanceM"]) < 23)
                or s["stopPositionM"] is not None
                or s["occludedSides"]
                or s.get("laneEndAheadM")
                or p["targetLaneSide"]
                or p.get("turnApexAheadM") is not None
            ):
                continue
            for a in s["actors"]:
                a = {**a, "footprint": a.get("observedFootprint", a["footprint"])}
                track = next((t for t in o["surround"]["tracks"] if t["id"] == a["id"]), None)
                x = model.observation(a, track, v)
                if x is None:
                    continue
                active = bool(h and h["id"] == a["id"])
                if active and (h["side"] != "left" or h.get("predicted") or h["crossing"]):
                    continue
                eligible = (
                    p["reason"] in (None, "front corner occupied")
                    and model.support(a, x, o["vision"]["frontGapM"])
                    and model.sweeps_clear(a, track, v, path_for(p), forecast_intersection)
                )
                yield [
                    f,
                    x,
                    margin(p, frames, f),
                    bool(eligible),
                    active and p["reason"] == "front corner occupied",
                ]


def fit(rows):
    x = np.array([e[1] for e in rows])
    y = np.clip([e[2] for e in rows], 0.0, 1.6)
    return tuple(np.linalg.solve(x.T @ x + 2 * np.eye(model.SIZE), x.T @ y).tolist())


def grade(rows, w):
    accepted = [
        (f, d, m)
        for f, x, d, eligible, m in rows
        if eligible and model.predict(x, w) >= 2 * model.SIDE_MARGIN
    ]
    return {
        "samples": len(rows),
        "supported": len(accepted),
        "minimum": min((d for _, d, _ in accepted), default=None),
        "shortfalls": sum(d < model.SIDE_MARGIN for _, d, _ in accepted),
        "blocked": [f for f, d, m in accepted if m],
    }


def train(root, parent, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = {k: list(collect(root, k, n)) for k, n in (*TRAIN, *DEVELOPMENT)}
    if len(rows) != len(TRAIN) + len(DEVELOPMENT):
        raise ValueError("Repeated traffic seed")
    (out / "labels.json").write_text(json.dumps(rows))

    def learn(skip=None):
        return fit([e for k, _ in TRAIN if k != skip for e in rows[k]])

    w = learn()
    cv = {k: grade(rows[k], learn(k)) for k, _ in TRAIN}
    tests = {k: grade(rows[k], w) for k, _ in DEVELOPMENT}
    ok = (
        sum(len(t["blocked"]) for t in tests.values()) >= 4
        and sum(t["supported"] for t in tests.values()) >= 25
        and not any(t["shortfalls"] for t in [*cv.values(), *tests.values()])
    )
    report = {"passed": ok, "weights": w, "cv": cv, "development": tests}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if ok:
        export(parent, out, w, module=model, key="beta")
    print(ok, {k: r for k, r in tests.items() if r["supported"]}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "out"):
        ap.add_argument(k, type=Path)
    train(**vars(ap.parse_args()))
