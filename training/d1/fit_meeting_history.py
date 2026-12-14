"""Train temporal opposing-traffic forecasts against independent, paired traffic recordings."""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS, SECTIONS, paired_tape
from fit_parallel_clearance import margin, path_for
from fit_queue_tracking import export
from label_body_motion import transform

from drivers.local_vision import meeting_history as model
from drivers.local_vision.oncoming import reference
from drivers.local_vision.trajectory_planner import forecast_intersection

TRAIN = ((8421, False), (152003, False), (152009, False), (503033, True), (507013, True), (509033, True))
DEV = (
    (11003, True),
    (17389, False),
    (29443, False),
    *((k, True) for k in (*SECTIONS, *DEPTH_SECTIONS) if (k, True) not in TRAIN),
)


def targets(row, lane, boxes):
    side, _drift, _theta, _slope, _vx, vz, z, v = row[:8]
    t = max(0.35, min(2.5, z / (v - vz)))
    j = round(t * 5)
    q = boxes[j] if boxes else None
    if not q:
        return
    w = reference(lane, q[1])
    if not w:
        return
    return [q[0] - w[0] - side, (math.degrees(q[2] - math.atan(w[1])) + 90) % 180 - 90]


def collect(root, seed, native, *, corner=None):
    src, frames = paired_tape(root, seed, native)
    hist = {}
    with src.open() if native else gzip.open(src) as stream:
        for y in map(json.loads, stream):
            s = y["roadScene" if native else "scene"]
            f = y["observationFrame" if native else "frame"]
            o = y["observation"]
            v = o["vehicle"]["wheelSpeedMps"]
            p = s["plans"][1]
            actors = [{**a, "footprint": a.get("observedFootprint", a["footprint"])} for a in s["actors"]]
            hist = model.history(hist, actors, o["vehicle"], f)
            if f not in frames or f + 180 not in frames or v <= 1 or p["name"] != "proceed":
                continue
            obs, cars = frames[f]
            lane = s["lane"]
            zone = bool(s["crosswalk"] or (s.get("junction") and abs(s["junction"]["distanceM"]) < 23))
            gap = o["vision"]["frontGapM"]
            conflict = p.get("conflict")
            for a in actors:
                history = hist.get(a["id"], [])
                if corner is None:
                    u = model.observation(a, v, lane, history, zone)
                else:
                    u = corner(v, a, lane, history)
                if u is None:
                    continue
                b = a["footprint"]
                x, z = b["center"]
                pairs = []
                for i, car in cars.items():
                    if (
                        car[1] not in ("car", "truck", "bus", "van")
                        or abs(b["widthM"] - car[5]) >= 0.85
                        or abs(b["lengthM"] - car[6]) >= 3.6
                    ):
                        continue
                    w = transform(car, obs)
                    pairs.append((math.hypot(x - w[0], z - w[1]), i))
                pairs.sort()
                lab = None
                if (
                    pairs
                    and pairs[0][0] < max(1.8, 0.09 * z)
                    and (len(pairs) == 1 or pairs[1][0] > pairs[0][0] + 0.85)
                ):
                    future = [frames[f + j * 12][1].get(pairs[0][1]) for j in range(16)]
                    samples = [transform(box, obs).tolist() if box else None for box in future]
                    if corner is None:
                        lab = targets(u,lane,samples)
                    elif all(samples[:6]):
                        yield f, p["targetMps"], u, lane, samples[:6]
                if corner is not None:
                    continue
                audit = None
                if (
                    conflict
                    and conflict["actor"] == a["id"]
                    and conflict["timeS"] >= 0.75
                    and v >= 2
                    and p["targetMps"] >= 1.25
                    and (gap is None or gap >= max(6, v))
                    and s["stopPositionM"] is None
                    and not (
                        p["targetLaneSide"]
                        or p.get("turnApexAheadM")
                        or s["occludedSides"]
                        or o["surround"]["cornerHazard"]
                    )
                ):
                    audit = (
                        f,
                        conflict,
                        actors,
                        v,
                        lane,
                        {a["id"]: history},
                        zone,
                        path_for(p),
                        margin(p, frames, f),
                    )
                if lab or audit:
                    yield u, lab, audit


def train(rows):
    x, y = map(np.asarray, zip(*[(u, lab) for u, lab, _ in rows if lab]))
    z = np.clip((x - x.mean(0)) / np.maximum(x.std(0), 0.001), -4, 4)
    X = np.column_stack([np.ones(len(z)), z])
    coef = []
    for j in range(2):
        yy = y[:, j]
        weights = np.ones(len(z))
        for _ in range(6):
            b = np.linalg.solve(X.T @ (weights[:, None] * X) + np.eye(X.shape[1]) * 8, X.T @ (weights * yy))
            weights = 1 / np.maximum(1, abs(X @ b - yy) / (0.32 if not j else 3.8))
        coef.append(b)
    return tuple(np.r_[x.mean(0), np.maximum(0.001, x.std(0)), np.array(coef).T.ravel()].tolist())


def check(rows, weights):
    fixed = []
    err = []
    for u, lab, r in rows:
        support = model.linear_encounter if isinstance(weights, dict) else model.supported
        if not support(u) or u[5] < -23:
            continue
        if lab:
            pred = model.predict(u, weights)
            err.append([abs(lab[0]), abs(pred[0] - lab[0]), abs(lab[1] - u[2]), abs(pred[1] - lab[1])])
        if r:
            f, con, actors, v, lane, hist, zone, path, y = r
            if model.verify(con, actors, v, lane, hist, zone, weights, path, forecast_intersection):
                fixed.append([f, y])
    return {"exposures": len(err), "mae": np.mean(err, 0).tolist() if err else [], "revised": fixed}


def fit(root, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = {k: list(collect(root, k, n)) for k, n in (*TRAIN, *DEV)}
    assert len(rows) == len(TRAIN) + len(DEV)

    def learn(skip=None):
        return train([r for k, _ in TRAIN if k != skip for r in rows[k]])

    beta = learn()
    cv = {k: check(rows[k], learn(k)) for k, _ in TRAIN}
    dev = {k: check(rows[k], beta) for k, _ in DEV}
    revised = [r for group in (cv, dev) for a in group.values() for r in a["revised"]]

    def aggregate(group):
        return np.average(
            [a["mae"] for a in group.values() if a["mae"]],
            axis=0,
            weights=[a["exposures"] for a in group.values() if a["mae"]],
        ).tolist()

    scores = [aggregate(g) for g in (cv, dev)]
    ok = (
        all(x1 <= x0 and y1 < 0.7 * y0 for x0, x1, y0, y1 in scores)
        and len(revised) >= 15
        and min(g for f, g in revised) > 0.55
    )
    report = {
        "passed": ok,
        "cv": cv,
        "development": dev,
        "scores": scores,
        "training": sum(bool(lab) for k, _ in TRAIN for _, lab, _ in rows[k]),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + chr(10))
    print(ok, scores, len(revised), flush=True)
    if ok:
        export(parent, out, beta, module=model, key="beta")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "out"):
        ap.add_argument(arg, type=Path)
    fit(**vars(ap.parse_args()))
