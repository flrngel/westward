"""Supervise a three-second lane comparison using strictly separate traffic seeds."""

import argparse
from collections import deque
import json
import math
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from decision_dataset import rows
from drivers.local_vision.lane_change import lane_offset
from drivers.local_vision.lane_queue import axis, corridor, features, threshold
from drivers.local_vision.range_quality import probability


def clearance(actors, curve, shift, pose):
    x0, z0, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    # Operator references stop at 45 m. Reserve a full bus half length
    # and the ego nose. Never assign unobserved road to an empty lane.
    room = [34.0, 34.0]
    for a in actors:
        ax, az = a["center"]
        x = x0 + c * ax + s * az
        z = z0 - s * ax + c * az
        ang = yaw + math.radians(a["axisDeg"])
        w, l = a["widthM"] * 0.5, a["lengthM"] * 0.5
        width = abs(math.cos(ang)) * w + abs(math.sin(ang)) * l
        length = abs(math.sin(ang)) * w + abs(math.cos(ang)) * l
        if z + length < z0 or z - length > z0 + 37:
            continue
        dx = x - axis(curve, z)
        for j, offset in enumerate((0.0, shift)):
            if abs(dx - offset) < 1.1 + width:
                room[j] = min(room[j], max(0.0, z - z0 - length - 2.33))
    return room[1] - room[0]


def samples(root, seed):
    sections = json.loads((root / str(seed) / "sections.json").read_text())
    for seg in sections["segments"]:
        f = root / seg["directory"]
        window = deque(maxlen=16)
        for r, ref in zip(
            rows(f / "drive.jsonl"),
            rows(f / "episodes/evaluator-traffic.jsonl"),
            strict=True,
        ):
            if r["observationFrame"] != ref["frame"]:
                raise ValueError("Misaligned truth")
            window.append((r, ref))
            if len(window) < 16:
                continue
            a, _ = window[0]
            if a["observationFrame"] % 24:
                continue
            sc = a["roadScene"]
            if abs(sc.get("laneOffsetFromItineraryM", 0.0)) > 0.25 or sc["crosswalk"]:
                continue
            nav = a["observation"]["routeEstimate"]
            bus = a["observation"]["vehicle"]
            vis = a["observation"]["vision"]
            curve = corridor(sc["lane"])
            if not curve:
                continue
            for side in (-1, 1):
                sh = lane_offset(sc["map"]["laneOptions"], side, 30)
                if sh is None:
                    continue
                x = features(
                    sc["actors"],
                    curve,
                    sh,
                    bus["wheelSpeedMps"],
                    vis["frontGapM"],
                    vis["closingMps"],
                    bus["yawRateDegS"],
                    sc["map"]["cameraSurfaceBands"],
                )
                if x is None:
                    continue
                lead = [
                    q
                    for q in sc["actors"]
                    if q["kind"] not in ("car", "truck", "bus")
                    and -8 < q["at"][1] < 30
                    and abs(q["at"][0]) < 7
                ]
                if lead:
                    continue
                dx = dz = h = 0.0
                y = []
                for i, (row, truth) in enumerate(window):
                    if i:
                        for tick in row["samples"]:
                            rate = math.radians(tick["yawRateDegS"]) / 60
                            dx += math.sin(h + rate / 2) * tick["wheelSpeedMps"] / 60
                            dz += math.cos(h + rate / 2) * tick["wheelSpeedMps"] / 60
                            h += rate
                    if i in (0, 5, 10, 15):
                        y.append(clearance(truth["actors"], curve, sh, (dx, dz, h)))
                if abs(h) < .15 and abs(dx) < 2.2:
                    yield [*x, *y, nav["stationM"]]


def fit(root, out):
    out.mkdir(parents=True, exist_ok=True)

    def get(seed):
        p = out / f"lanes-{seed}.npy"
        if not p.exists():
            np.save(p, np.asarray(list(samples(root, seed))))
        a = np.load(p)
        print(seed, a.shape, flush=True)
        return a

    t = np.concatenate([get(8421), get(17389)])
    v = get(29443)

    def label(g):
        return np.min(g[:, -5:-1], axis=1) > 9.0

    model = HistGradientBoostingClassifier(
        max_iter=72,
        min_samples_leaf=18,
        max_leaf_nodes=14,
        early_stopping=False,
        random_state=55,
    ).fit(t[:, :40], label(t))
    forest = {
        "bias": float(model._baseline_prediction[0, 0]),
        "trees": [],
        "threshold": 0.97,
    }
    for (tr,) in model._predictors:
        forest["trees"].append(
            [
                [
                    int(k["feature_idx"]),
                    float(k["num_threshold"]),
                    int(k["left"]),
                    int(k["right"]),
                ]
                if not k["is_leaf"]
                else [float(k["value"])]
                for k in tr.nodes
            ]
        )
    report = {"trainingSeeds": [8421, 17389], "validationSeed": 29443}
    for key, g in (("train", t), ("validation", v)):
        score = model.predict_proba(g[:, :40])[:, 1]
        np.testing.assert_allclose(
            score, [probability(forest, f) for f in g[:, :40]], atol=1e-11
        )
        mask = score >= np.array([threshold(forest, x) for x in g[:, :40]])
        report[key] = {
            "rows": len(g),
            "positives": int(label(g).sum()),
            "selected": int(mask.sum()),
            "confirmed": int(np.sum(mask & label(g))),
            "worseAtThreeSeconds": int(np.sum(mask & (g[:, -2] < 0))),
            "medianAdvantageM": float(np.median(g[mask, -2])) if mask.any() else None,
        }
    print(report, flush=True)
    (out / "lane_queue.json").write_text(
        json.dumps(forest, separators=(",", ":")) + "\n"
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    fit(a.root, a.output)
