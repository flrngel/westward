"""Learn optical following velocity from short, aligned camera track histories."""

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from drivers.local_vision.lead_velocity import predictors, velocity, estimate
from drivers.local_vision.lead_history import LeadHistory, predict
from drivers.local_vision.cruise import VisualLead
from decision_dataset import rows, dump


def observations(root, seed):
    for seg in json.loads((root / str(seed) / "sections.json").read_text())["segments"]:
        folder = root / seg["directory"]
        history = deque(maxlen=4)
        temporal, ranges = LeadHistory(), VisualLead()
        for step, truth in zip(
            rows(folder / "drive.jsonl"),
            rows(folder / "episodes/evaluator-traffic.jsonl"),
            strict=True,
        ):
            if step["observationFrame"] != truth["frame"]:
                raise ValueError("Unaligned observations")
            history.append((step, truth))
            if len(history) != 4:
                continue
            first, ref = history[0]
            obs = first["observation"]
            ego = obs["vehicle"]["wheelSpeedMps"]
            v = obs["vision"]
            t = first["observationFrame"] / 60
            raw = min(v["rangeSources"].values(), default=None)
            gap, speed = ranges.update(t, raw, ego)
            features = predictors(
                obs["surround"]["tracks"], v["mainLead"], v["wideLead"], gap, ego, speed
            )
            features = temporal.update(
                t,
                obs["vehicle"],
                v["mainLead"],
                v["wideLead"],
                features,
                velocity(features) if features else None,
                v["rearBrakeFaces"],
            )
            if raw is None or v["frontGapM"] is None or abs(raw - v["frontGapM"]) > 0.2:
                continue
            if not features:
                continue
            vehicles = []
            for actor in ref["actors"]:
                x, z = actor["center"]
                yaw = math.radians(actor["axisDeg"])
                if (
                    actor["kind"] not in ("car", "truck", "bus", "van")
                    or abs(x) > 2.1
                    or z < 2
                    or math.cos(yaw) < 0.9
                ):
                    continue
                gap = z - actor["lengthM"] / 2 - 2.33
                vehicles.append((gap, actor["actorId"], z))
            if not vehicles:
                continue
            gap, key, z = min(vehicles)
            if abs(gap - v["frontGapM"]) > max(1.4, gap * 0.22):
                continue
            target = next((a for a in truth["actors"] if a["actorId"] == key), None)
            if not target:
                continue
            yaw = dz = 0.0
            for record, _ in list(history)[1:]:
                for sample in record["samples"]:
                    yaw += math.radians(sample["yawRateDegS"]) / 60
                    dz += math.cos(yaw) * sample["wheelSpeedMps"] / 60
            fx, fz = target["center"]
            speed = (dz + math.cos(yaw) * fz - math.sin(yaw) * fx - z) / 0.6
            if -0.5 <= speed < 32:
                yield [*features, max(0.0, speed)]


def fit(corpus, out):
    out.mkdir(exist_ok=True, parents=True)

    def data(seed):
        p = out / f"windows-{seed}.npy"
        if not p.exists():
            np.save(p, np.asarray(list(observations(corpus, seed))))
        print(seed, np.load(p).shape, flush=True)
        return np.load(p)

    train = np.concatenate([data(8421), data(17389)])
    valid = data(29443)
    model = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.42,
        learning_rate=0.1,
        n_estimators=140,
        min_samples_leaf=15,
        max_depth=4,
        random_state=29,
    ).fit(train[:, :-1], train[:, -1])
    forest = dict(bias=float(model.init_.constant_[0, 0]), trees=[])
    for (tree,) in model.estimators_:
        t = tree.tree_
        forest["trees"].append(
            [
                [
                    int(k),
                    round(float(t.threshold[i]), 7),
                    int(t.children_left[i]),
                    int(t.children_right[i]),
                ]
                if k >= 0
                else [round(float(t.value[i, 0, 0] * model.learning_rate), 8)]
                for i, k in enumerate(t.feature)
            ]
        )
    (out / "lead_history.json").write_text(
        json.dumps(forest, separators=(",", ":")) + "\n"
    )
    report = dict(trainingSeeds=[8421, 17389], validationSeed=29443)
    for split, rows_ in (("train", train), ("validation", valid)):
        expected = rows_[:, -1]
        pred = np.array([predict(row[:-1], forest) for row in rows_])

        def metrics(x):
            return dict(
                mae=float(abs(expected - x).mean()),
                stoppedOverTwo=int(sum((expected < 0.3) & (x > 2))),
                underByFive=int(sum(x < expected - 5)),
                overByFive=int(sum(x > expected + 5)),
            )

        report[split] = dict(
            samples=len(rows_), baseline=metrics(rows_[:, 14]), learned=metrics(pred)
        )
    print(report)
    dump(out / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fit(args.corpus, args.output)
