"""Fit a 1.2 s clearance forecast for one-step constant-speed proposals."""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from decision_dataset import rows, traffic
from sklearn.ensemble import HistGradientBoostingClassifier

from drivers.local_vision.cruise import VisualLead, following_target
from drivers.local_vision.flow_window import FlowWindow, eligible
from drivers.local_vision.lead_history import LeadHistory
from drivers.local_vision.lead_history import predict as predict_lead
from drivers.local_vision.lead_velocity import predictors, velocity
from drivers.local_vision.range_quality import probability


def data(root, seed):
    m = json.loads((root / str(seed) / "sections.json").read_text())
    for seg in m["segments"]:
        p = root / seg["directory"]
        readings = deque(maxlen=7)
        hist = FlowWindow()
        lead = VisualLead()
        tracker = LeadHistory()
        for r, tru in zip(rows(p / "drive.jsonl"), rows(p / "episodes/evaluator-traffic.jsonl"), strict=True):
            if r["observationFrame"] != tru["frame"]:
                raise ValueError("Unaligned traffic")
            obs = r["observation"]
            bus = obs["vehicle"]
            v = obs["vision"]
            ego = bus["wheelSpeedMps"]
            main, wide = v["mainLead"], v["wideLead"]
            raw = min(v["rangeSources"].values(), default=None)
            tracks = obs["surround"]["tracks"]
            now = tru["frame"] / 60
            gap, speed = lead.update(now, raw, ego)
            base = predictors(tracks, main, wide, gap, ego, speed)
            if base:
                speed = velocity(base)
            prev = tracker.update(now, bus, main, wide, base, speed, v["rearBrakeFaces"])
            if prev:
                speed = predict_lead(prev)
            if v["occludedGapM"] is not None and (gap is None or gap > v["occludedGapM"]):
                gap, speed = v["occludedGapM"], 0
            v = dict(v, frontGapM=gap, closingMps=ego - speed if speed is not None else None)
            x = hist.observe(bus, v, tracks, r["modelInput"]["road"]["forwardStripSurface"])
            readings.append((x, traffic(tru), ego))
            if len(readings) < 7:
                continue
            x, first, initial = readings[0]
            if x is None:
                continue
            distance = 0
            prior = initial
            clearance = []
            for j, (_, t, s) in enumerate(readings):
                if j:
                    distance += 0.1 * (prior + s)
                prior = s
                clearance.append(min(70.0, t.gap + distance - 0.2 * j * initial))
            yield [*x, min(clearance), min(80, first.gap), min(80, min(t.person for _, t, _ in readings))]


def fit(root, out):
    out.mkdir(exist_ok=True, parents=True)

    def stored(k):
        p = out / f"flow-{k}.npy"
        if not p.exists():
            np.save(p, np.asarray(list(data(root, k))))
        print(k, np.load(p).shape, flush=True)
        return np.load(p)

    train = np.vstack([stored(k) for k in [8421, 17389]])
    valid = stored(29443)

    def target(d):
        return (d[:, -3] > 2.7 + 0.65 * d[:, 0]) & (d[:, -1] > 12)

    def approaches(d):
        v, g, rate = d[:, :3].T
        base = np.array([following_target(18, ego, ego - c, gap) for ego, c, gap in zip(v, rate, g)])
        return (base < v + 0.2) & (g > 2.7 + 0.4 * v + v * v / 11.2) & (g < 36)

    n = 60
    model = HistGradientBoostingClassifier(
        max_iter=n,
        learning_rate=0.1,
        min_samples_leaf=18,
        max_leaf_nodes=18,
        early_stopping=False,
        random_state=38,
    ).fit(train[:, :-3], target(train), sample_weight=np.where(approaches(train), 2.0, 1.0))
    forest = {"bias": float(model._baseline_prediction[0, 0]), "trees": []}
    for (tree,) in model._predictors:
        forest["trees"].append(
            [
                [int(k["feature_idx"]), float(k["num_threshold"]), int(k["left"]), int(k["right"])]
                if not k["is_leaf"]
                else [float(k["value"])]
                for k in tree.nodes
            ]
        )
    forest["threshold"] = 0.95
    (out / "flow_window.json").write_text(json.dumps(forest, separators=(",", ":")) + "\n")
    report = {"trainingSeeds": [8421, 17389], "validationSeed": 29443}
    for name, group in (("train", train), ("validation", valid)):
        x = group[:, :-3]
        score = np.array([probability(forest, row) for row in x])
        if not np.allclose(score, model.predict_proba(x)[:, 1]):
            raise ValueError("Portable forecast differs from fitted scores")
        allowed = np.array([eligible(list(row)) for row in x]) & approaches(group)
        selected = allowed & (score >= forest["threshold"])
        report[name] = {
            "rows": len(group),
            "eligible": int(allowed.sum()),
            "selected": int(selected.sum()),
            "correct": int(sum(selected & target(group))),
            "closeConflict": int(sum(selected & (group[:, -3] < 2.7))),
            "personNear": int(sum(selected & (group[:, -1] < 12))),
        }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fit(args.corpus, args.output)
