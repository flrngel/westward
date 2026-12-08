"""Fit the short-range motion of a leader across camera association changes."""

import argparse
import json
from pathlib import Path
from collections import deque

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from decision_dataset import dump, rows, traffic
from drivers.local_vision.cruise import VisualLead, following_target
from drivers.local_vision.lead_velocity import predictors, velocity
from drivers.local_vision.range_quality import probability
from drivers.local_vision.gap_trace import GapTrace, braking_room


def observed(root, seed):
    m = json.loads((root / str(seed) / "sections.json").read_text())
    for segment in m["segments"]:
        f = root / segment["directory"]
        trace = GapTrace()
        ranges = VisualLead()
        ahead = deque(maxlen=5)
        for r, g in zip(
            rows(f / "drive.jsonl"),
            rows(f / "episodes/evaluator-traffic.jsonl"),
            strict=True,
        ):
            assert r["observationFrame"] == g["frame"]
            o = r["observation"]
            v = o["vision"]
            b = o["vehicle"]
            ego = b["wheelSpeedMps"]
            main, wide = v["mainLead"], v["wideLead"]
            sources = v["rangeSources"]
            raw = min(sources.values(), default=None)
            gap, speed = ranges.update(g["frame"] / 60, raw, ego)
            feats = predictors(o["surround"]["tracks"], main, wide, gap, ego, speed)
            if feats:
                speed = velocity(feats)
            q = trace.update(
                b,
                main,
                wide,
                sources,
                o["surround"]["tracks"],
                r["modelInput"]["road"]["forwardStripSurface"],
                speed,
            )
            ahead.append((q, traffic(g), ego))
            if len(ahead) < 5:
                continue
            first, ref, old = ahead[0]
            if first is None:
                continue
            gap = first[9]
            dz = 0.0
            speed = 23.0
            for i, (_, future, e) in enumerate(list(ahead)[1:], 1):
                dz += 0.1 * (old + e)
                old = e
                if i >= 2:
                    speed = min(speed, (future.gap + dz - gap) / (0.2 * i))
            if ref.gap < gap - 2 or ref.person < gap + 5:
                speed = 0.0
            yield [*first, min(ref.gap, 90), max(0.0, speed)]


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)

    def data(seed):
        f = out / f"trace-{seed}.npy"
        if not f.exists():
            np.save(f, np.asarray(list(observed(root, seed))))
        x = np.load(f)
        print(seed, x.shape, flush=True)
        return x

    train = np.concatenate([data(8421), data(17389)])
    val = data(29443)

    def measures(d):
        ego = d[:, 4]
        g = d[:, 9]
        base = d[:, 29]
        target = d[:, -1]
        active = np.array(
            [
                braking_room(e, gap) and following_target(18, e, s, gap) < e + 0.5
                for e, s, gap in zip(ego, base, g)
            ]
        )
        # The corridor has to remain open across three future observations.
        # Any closer vulnerable user or nearer occupied surface vetoes the label.
        return active, (target > np.maximum(2.0, ego - 0.5)) & (d[:, -2] > g - 1)

    active, labels = measures(train)
    model = HistGradientBoostingClassifier(
        learning_rate=0.105,
        max_iter=45,
        min_samples_leaf=20,
        max_leaf_nodes=16,
        early_stopping=False,
        random_state=56,
    ).fit(train[:, :-2], labels, sample_weight=np.where(active, 4.0, 1.0))
    forest = {
        "bias": float(model._baseline_prediction[0, 0]),
        "trees": [],
        "threshold": 0.90,
    }
    for (tree,) in model._predictors:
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
                for k in tree.nodes
            ]
        )
    (out / "gap_trace.json").write_text(
        json.dumps(forest, separators=(",", ":")) + "\n"
    )
    report = dict(trainingSeeds=[8421, 17389], validationSeed=29443)
    for split, records in (("train", train), ("validation", val)):
        active, truth = measures(records)
        scores = np.array([probability(forest, x) for x in records[:, :-2]])
        if not np.allclose(scores, model.predict_proba(records[:, :-2])[:, 1]):
            raise ValueError("Exported trace scores differ")
        chosen = (scores >= forest["threshold"]) & active
        report[split] = dict(
            windows=len(records),
            approaches=int(active.sum()),
            correct=int((chosen & truth).sum()),
            incorrect=int((chosen & ~truth).sum()),
            potentiallyStationary=int((chosen & (records[:, -1] < 1)).sum()),
        )
    dump(out / "report.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.corpus, args.output)
