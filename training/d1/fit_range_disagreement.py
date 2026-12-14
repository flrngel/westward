"""Build camera-only range examples. Physical targets come from separate traffic tapes."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, deque
from pathlib import Path

import numpy as np
from audit_yield_time import read_pairs
from fit_oblique_motion import DEPTH_SECTIONS, paired_tape
from measure_corridor import SECTIONS, TEACHERS, clearance, sweep
from safetensors.numpy import load_file, save_file

from drivers.local_vision.cruise import following_speed_after_step
from drivers.local_vision.rolling_pace import infer


def features(s, q, history, frame):
    v = q["vision"]
    ego = q["vehicle"]
    a = [
        v.get(k) or 0
        for k in (
            "frontGapM",
            "closingMps",
            "laneHeadingDeg",
            "laneOffsetM",
            "laneInlierFraction",
            "occludedGapM",
        )
    ]
    a += [
        float(bool(v.get(k)))
        for k in (
            "rangeAcquired",
            "rangeObserved",
            "openingTrace",
            "provisionalRange",
            "rearBrakeFaces",
            "rearLampHousings",
            "trackedRearPanel",
        )
    ]
    a += [ego[k] for k in ("wheelSpeedMps", "yawRateDegS", "pitchDeg", "rackDeg")]
    for k in ["mainLead", "wideLead"]:
        lead = v[k] or {}
        a += [
            lead.get(key) or 0
            for key in ["gapM", "rightM", "inPath", "clippedSide", "confidence", "monocularGapM"]
        ]
        a += (lead.get("imageBox") or [0] * 4)[2:]
        a += [bool(lead.get("kind") in ("bus", "truck"))]
    a += [
        bool(
            v["mainLead"]
            and v["wideLead"]
            and v["mainLead"].get("trackId") is not None
            and v["mainLead"].get("trackId") == v["wideLead"].get("trackId")
        )
    ]
    lane = s["lane"]
    items = []
    for tr in s["actors"]:
        b = tr.get("observedFootprint", tr["footprint"])
        x, z = b["center"]
        if z < 1 or z > 46:
            continue
        y = math.radians(b.get("axisDeg") or 0)
        cs = abs(math.cos(y))
        sn = abs(math.sin(y))
        dx = abs(x - np.interp(z, [p[1] for p in lane], [p[0] for p in lane]))
        edge = dx - 0.5 * (b["widthM"] * cs + b["lengthM"] * sn)
        gap = z - 2.33 - 0.5 * (b["lengthM"] * cs + b["widthM"] * sn)
        items.append(
            [
                gap,
                edge,
                dx,
                sn,
                b.get("cameraCount") or 0,
                b.get("boxIoU") or 0,
                tr["confidence"],
                tr["ageS"],
                b["widthM"],
                b["lengthM"],
            ]
        )
    a += [min([f[0] for f in items if f[1] < maxedge] + [45]) for maxedge in (0.4, 1.1, 1.6, 2.3)]
    a += [min([f[1] for f in items if f[0] < d] + [10]) for d in (10, 18, 25)]
    a += min(items, key=lambda f: abs(f[0] - a[0]) + max(0.0, f[1] - 1) * 2, default=[0] * 10)
    if history and frame != history[-1][0] + 12:
        history.clear()
    # Previous combined gap and closure, two camera ranges, three projected
    # gaps and two lateral clearances. History covers at most 0.8 seconds.
    past = a[:2] + [a[17], a[26]] + a[36:39] + a[40:42]
    history.append((frame, past))
    a += history[max(0, len(history) - 2)][1] + history[0][1]
    return a


def collect(src, bodies, native):
    hist = deque(maxlen=5)
    with src.open() if native else gzip.open(src) as f:
        for r in map(json.loads, f):
            fr = r["observationFrame" if native else "frame"]
            s = r["roadScene" if native else "scene"]
            q = r["observation"]
            v = q["vision"]
            g = v["frontGapM"]
            p = s["plans"][1]
            x = features(s, q, hist, fr)
            if not (
                g
                and 2 < g < 22
                and q["vehicle"]["wheelSpeedMps"] > 1
                and p["name"] == "proceed"
                and p["allowed"]
                and s["signal"]["aspect"] not in ("red", "amber")
                and s["stopPositionM"] is None
                and fr in bodies
                and fr + 60 in bodies
            ):
                continue
            curve = sweep(p["path"])
            if curve is None:
                continue
            current = bodies[fr][0]
            ds = [clearance(curve, bodies[fr + step][1], current)[0] for step in range(0, 61, 12)]
            caution = bool(
                s["rule"]
                or s["crosswalk"]
                or s["occludedSides"]
                or v["rearBrakeFaces"]
                or q["surround"]["cornerHazard"]
                or p["conflict"]
                or (s["junction"] and abs(s["junction"]["distanceM"]) < 22)
                or any(
                    t["kind"] not in ("car", "truck", "bus")
                    and abs(t["at"][0]) < 6
                    and -3 < t["at"][1] < 28
                    for t in s["actors"]
                )
            )
            brake = bool(
                native and r["decisionInterval"]["maneuver"] == "proceed" and r["command"]["brake"] > 0.01
            )
            # Screening only. At the original camera range, could a zero-pedal
            # step still respect the reserve for a stationary leader?
            speed = q["vehicle"]["wheelSpeedMps"]
            coast = -0.92 - 0.0024 * speed**2 + 9.81 * math.sin(math.radians(q["vehicle"]["pitchDeg"]))
            room = speed + 0.2 * coast <= following_speed_after_step(speed, g, 0.0, 0.2)
            sources = v["rangeSources"]
            closest = min(sources.values(), default=None)
            source = "+".join(sorted(k for k, value in sources.items() if value == closest)) or "retained"
            yield fr, x, ds, caution, brake, room, source


# Fixed seed sets. A recorded instructor and a D1 run sharing a traffic
# seed cannot appear on opposite sides of the split.
CALIBRATION = (29443, 509017, 509033, 481091)
TRAINING = (8421, 17389, 152003, 152009, 367021, 439031, 481093, 503011, 503033, 503047, 507013)
MODEL = "range-disagreement.safetensors"


def examples(rows):
    frames, x, distances, caution, brakes, room, source = map(np.asarray, zip(*rows, strict=True))
    x = x.astype(float)
    nearest = distances.min(axis=1)
    return x, nearest, (~caution) & (x[:, 0] < 18), brakes, frames, room, source


def corpus(root, seeds):
    rows = []
    for seed in seeds:
        native = seed in SECTIONS or seed in DEPTH_SECTIONS
        if seed in (61583, 11003) or (not native and seed not in TEACHERS):
            raise ValueError("Unexpected training source")
        rows.extend(collect(*paired_tape(root, seed, native), native))
    return examples(rows)


def score(model, data, events=None):
    x, distances, eligible, braking, frames, room, source = data
    logits = np.array([infer(model, row) for row in x])
    selected = eligible & (logits > model["parameters"][2])
    clear = distances > 20
    if events:
        with events.open("x", newline="") as stream:
            output = csv.writer(stream)
            output.writerow(
                [
                    "frame",
                    "seconds",
                    "cameraGapM",
                    "closestRangeSource",
                    "wheelMph",
                    "score",
                    "proceedAndBraking",
                    "reserveForCoast",
                    "replayMinMThrough1s",
                ]
            )
            for i in np.flatnonzero(selected):
                output.writerow(
                    [
                        int(frames[i]),
                        frames[i] / 60,
                        x[i, 0],
                        source[i],
                        round(x[i, 13] / 0.44704, 2),
                        round(1 / (1 + math.exp(-float(logits[i]))), 6),
                        int(braking[i]),
                        int(room[i]),
                        round(distances[i], 3),
                    ]
                )
    return {
        "examples": len(x),
        "eligible": int(eligible.sum()),
        "eligibleBrakingWithClearPreview": int((eligible & clear & braking).sum()),
        "flagged": int(selected.sum()),
        "flaggedBraking": int((selected & braking).sum()),
        "flaggedBrakingInsideCoastingReserve": int((selected & braking & room).sum()),
        "closestSourceDuringFlaggedBraking": dict(Counter(source[selected & braking].tolist())),
        "flaggedWithIntrusion": int((selected & ~clear).sum()),
        "flaggedBrakingWithIntrusion": int((selected & ~clear & braking).sum()),
        "distinctWindows": int((np.diff(frames[selected]) > 12).sum() + bool(selected.any())),
        "minMeasuredM": round(float(distances[selected].min()), 3) if selected.any() else None,
    }


def train(root, out):
    from fit_wheel_response import forest
    from sklearn.ensemble import GradientBoostingClassifier

    if set(CALIBRATION).intersection(TRAINING):
        raise ValueError("The traffic splits overlap")
    x, d, *_ = corpus(root, TRAINING)
    cx, cd, mask, *_ = corpus(root, CALIBRATION)
    m = GradientBoostingClassifier(
        n_estimators=110, max_depth=3, min_samples_leaf=9, learning_rate=0.08, random_state=487
    )
    m.fit(x, d > 20)
    nodes, offset = forest(m)
    prior = m.init_.class_prior_
    params = np.array([math.log(prior[1] / prior[0]), m.learning_rate, 0.0])
    weights = {"forest": nodes, "offset": offset, "parameters": params}
    logit = np.array([infer(weights, row) for row in cx])
    np.testing.assert_allclose(logit, m.decision_function(cx), atol=1e-10)
    # Strictly exceed every negative in the eligible calibration subset.
    params[2] = max(math.log(19.0), float(logit[mask & (cd <= 20)].max()))
    out.mkdir(parents=True, exist_ok=True)
    save_file(weights, out / MODEL, metadata={"schema": "offline-range-disagreement-v1"})
    loaded = load_file(out / MODEL)
    for k, v in weights.items():
        np.testing.assert_array_equal(v, loaded[k])
    info = {
        "trainingSeeds": TRAINING,
        "calibrationSeeds": CALIBRATION,
        "examples": len(x),
        "clear": int((d > 20).sum()),
        "calibrationExamples": len(cx),
        "calibrationFlags": int((mask & (logit > params[2])).sum()),
        "threshold": float(1 / (1 + math.exp(-params[2]))),
        "sha256": hashlib.sha256((out / MODEL).read_bytes()).hexdigest(),
    }
    (out / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


def inspect(out, source, replay, events=None):
    # The evaluator never trains or changes the model. The physical labels are
    # separate from the observation matrix, including on the scored drive.
    info = json.loads((out / "training.json").read_text())
    digest = hashlib.sha256((out / MODEL).read_bytes()).hexdigest()
    if digest != info["sha256"]:
        raise ValueError("Changed range model")
    receipt = json.loads(source.with_suffix(".result.json").read_text())
    seed = receipt["seed"]
    if seed in info["trainingSeeds"] + info["calibrationSeeds"]:
        raise ValueError("Expected independent traffic")
    stats = Counter()
    h = hashlib.sha256()
    bodies = {}
    for r, pose in read_pairs(source, replay, stats, h):
        if r["operator"]["trafficSeed"] != seed:
            raise ValueError("Mismatched traffic")
        bodies[r["observationFrame"]] = pose
    if stats["ticks"] != receipt["controlTicks"] or not stats["anchors"]:
        raise ValueError("Incomplete replay")
    result = score(load_file(out / MODEL), examples(collect(source, bodies, True)), events)
    print(
        json.dumps(
            {"seed": seed, "modelSHA256": digest, "driveSHA256": h.hexdigest(), **stats, **result}, indent=2
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("root", type=Path)
    fit.add_argument("out", type=Path)
    check = sub.add_parser("inspect")
    check.add_argument("out", type=Path)
    check.add_argument("source", type=Path)
    check.add_argument("replay", type=Path)
    check.add_argument("--events", type=Path, help="New CSV file for operator review only")
    a = p.parse_args()
    if a.action == "train":
        train(a.root, a.out)
    else:
        inspect(a.out, a.source, a.replay, a.events)
