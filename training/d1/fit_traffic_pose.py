"""Learn the correction to measured pose and short-term motion on independent traffic seeds."""

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from decision_dataset import dump, rows
from sklearn.ensemble import HistGradientBoostingRegressor

from drivers.local_vision.oncoming import estimate, reference
from drivers.local_vision.traffic_pose import correction, wrap
from drivers.local_vision.lane_history import LaneHistory


def observations(root, seed, temporal=False):
    manifest = json.loads((root / str(seed) / "sections.json").read_text())
    for seg in manifest["segments"]:
        folder = root / seg["directory"]
        history = deque(maxlen=6)
        sensor = LaneHistory()
        for step, truth in zip(
            rows(folder / "drive.jsonl"), rows(folder / "episodes/evaluator-traffic.jsonl"), strict=True
        ):
            if step["observationFrame"] != truth["frame"]:
                raise ValueError("Unaligned observations")
            history.append((step, truth))
            if len(history) != 6:
                continue
            first, ref = history[0]
            scene = first["roadScene"]
            near = scene["junction"] and abs(scene["junction"]["distanceM"]) < 23
            speed = first["observation"]["vehicle"]["wheelSpeedMps"]
            tracks = {a["id"]: a for a in first["observation"]["surround"]["tracks"]}
            future = {a["actorId"]: a for a in truth["actors"]}
            heading = dx = dz = 0.0
            for record, _ in list(history)[1:]:
                for measurement in record["samples"]:
                    heading += math.radians(measurement["yawRateDegS"]) / 60
                    dx += math.sin(heading) * measurement["wheelSpeedMps"] / 60
                    dz += math.cos(heading) * measurement["wheelSpeedMps"] / 60
            motors = [a for a in ref["actors"] if a["kind"] in ("truck", "car", "bus", "van")]
            windows = sensor.observe(scene["actors"], scene["lane"], bool(near or scene["crosswalk"]), speed, tracks)
            for actor in scene["actors"]:
                if actor["kind"] not in ("car", "truck", "bus") or "observedFootprint" not in actor:
                    continue
                shape = actor["observedFootprint"]
                features = windows.get(actor["id"])
                if not features:
                    continue
                x, z = shape["center"]
                candidates = sorted((math.dist((x, z), a["center"]), i) for i, a in enumerate(motors))
                if (
                    not candidates
                    or candidates[0][0] > min(5.0, 1.85 + abs(z) * 0.11)
                    or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.6)
                ):
                    continue
                actor_ref = motors[candidates[0][1]]
                ax, az = actor_ref["center"]
                key = actor_ref["actorId"]
                if key not in future:
                    continue
                fx, fz = future[key]["center"]
                mx = dx + math.cos(heading) * fx + math.sin(heading) * fz - ax
                mz = dz - math.sin(heading) * fx + math.cos(heading) * fz - az
                if math.hypot(mx, mz) > 35:
                    continue
                # Reconstruct lane coordinates at the position of the observed vehicle.
                _center, slope = reference(scene["lane"], z)
                lane_yaw = math.degrees(math.atan(slope))
                yaw = wrap(actor_ref["axisDeg"] - lane_yaw)
                # The trajectory roll-out already follows the road. Remove
                # lane curvature from the learned residual to avoid counting
                # the same turn twice in the temporal model.
                end = reference(scene["lane"], z + mz) if temporal else None
                curvature = (end[0] - _center - slope * mz) if end and 1 < z + mz < 30 else 0.
                yield [
                    *(features if temporal else features[:30]),
                    ax - x,
                    az - z,
                    yaw,
                    mx - slope * mz - curvature,
                    mz,
                    actor_ref["lengthM"],
                    actor_ref["widthM"],
                ]


def samples(root, out, seed, temporal=False):
    prefix = "history" if temporal else "tracks"
    path = out / f"{prefix}-{seed}.npy"
    if not path.exists():
        np.save(path, np.asarray(list(observations(root, seed, temporal)), dtype=np.float32))
    print(seed, np.load(path, mmap_mode="r").shape, flush=True)


def fit(out, temporal=False):
    prefix = "history" if temporal else "tracks"
    count = 50 if temporal else 30
    train = np.concatenate([np.load(out / f"{prefix}-{seed}.npy") for seed in (8421, 17389)])
    valid = np.load(out / f"{prefix}-29443.npy")
    models = {}
    for i, key in ((0, "x"), (2, "yaw"), (3, "drift"), (5, "intrusion")):

        def target(rows, i=i, key=key):
            if key == "intrusion":
                length, width = rows[:, -2], rows[:, -1]
                yaw = np.radians(rows[:, -5])
                edge = 0.5 * (abs(np.cos(yaw)) * width + abs(np.sin(yaw)) * length)
                current = rows[:, 2] + rows[:, -7]
                lateral = np.sign(current) * (current + rows[:, -4])
                return (np.minimum(abs(current), lateral) - edge < 1.25).astype(float)
            y = rows[:, count + i].copy()
            if key == "yaw":
                y = (y - rows[:, 3] + 90.0) % 180.0 - 90.0
            return y

        model = HistGradientBoostingRegressor(
            loss="squared_error" if key == "intrusion" else "absolute_error",
            learning_rate=0.12,
            max_iter=96 if temporal else 72,
            min_samples_leaf=24,
            max_leaf_nodes=20 if temporal else 16,
            early_stopping=False,
            random_state=53,
        ).fit(train[:, :count], target(train))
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
        x = valid[:, :count]
        predicted = model.predict(x)
        ref = target(valid)
        print(key, len(ref), np.mean(abs(predicted - ref)), flush=True)
        assert np.allclose(predicted[:100], [estimate(forest, v) for v in x[:100]])
        models[key] = forest
    report = {
        "trainingSeeds": [8421, 17389],
        "validationSeed": 29443,
        "train": len(train),
        "validation": len(valid),
    }
    # Lateral intrusion proxy. The motion label measures one second of travel in
    # the fixed camera frame. It does not certify a collision-free trajectory.
    kept = valid[(abs(valid[:, 2]) > 1.95) & (valid[:, 1] > -4) & (valid[:, 1] < 38)].astype(float)
    adjustments = [correction(models, f) for f in kept[:, :count].tolist()]

    def occupancy(dx, yaw, drift, width, length):
        extent = 0.5 * (abs(np.cos(np.radians(yaw))) * width + abs(np.sin(np.radians(yaw))) * length)
        return abs(kept[:, 2] + dx + drift) - extent

    truth = occupancy(kept[:, -7], kept[:, -5], kept[:, -4], kept[:, -1], kept[:, -2])
    raw = occupancy(0.0, kept[:, 3], kept[:, 6], kept[:, 9], kept[:, 8])
    x, angle, drift, allowance = np.array([c or (0.0, 0.0, f[6], 0.0) for c, f in zip(adjustments, kept)]).T
    corrected = occupancy(x, kept[:, 3] + angle, drift, kept[:, 9], kept[:, 8]) - allowance
    estimates = {"measured": raw, "estimated": corrected}
    if temporal:
        single = json.loads((Path(__file__).resolve().parents[2] / "drivers/local_vision/traffic_pose.json").read_text())
        prior = [correction(single, f[:30]) for f in kept.tolist()]
        x, angle, drift, allowance = np.array([c or (0., 0., f[6], 0.) for c, f in zip(prior, kept)]).T
        estimates["single"] = occupancy(x, kept[:, 3] + angle, drift, kept[:, 9], kept[:, 8]) - allowance
    for name, edge in estimates.items():
        report[name] = {
            "falseIntrusions": int(((edge < 1.1) & (truth > 1.4)).sum()),
            "missedIntrusions": int(((edge > 1.4) & (truth < 1.1)).sum()),
        }
    dump(out / "validation.json", report)
    print(report)
    (out / ("lane_history.json" if temporal else "traffic_pose.json")).write_text(json.dumps(models, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--temporal", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for seed in (8421, 17389, 29443):
        samples(args.corpus, args.output, seed, args.temporal)
    fit(args.output, args.temporal)
