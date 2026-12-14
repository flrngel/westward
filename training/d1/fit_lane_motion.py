"""Fit lateral drift to one-second outcomes on separate historical traffic seeds."""

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from decision_dataset import rows, dump
from drivers.local_vision.lane_motion import motion_features


def observations(root, seed):
    manifest = json.loads((root / str(seed) / "sections.json").read_text())
    for seg in manifest["segments"]:
        folder = root / seg["directory"]
        history = deque(maxlen=6)
        for step, truth in zip(rows(folder / "drive.jsonl"), rows(folder / "episodes/evaluator-traffic.jsonl"), strict=True):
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
            heading = dx = dz = 0.
            for record, _ in list(history)[1:]:
                for measurement in record["samples"]:
                    heading += math.radians(measurement["yawRateDegS"]) / 60
                    dx += math.sin(heading) * measurement["wheelSpeedMps"] / 60
                    dz += math.cos(heading) * measurement["wheelSpeedMps"] / 60
            for actor in scene["actors"]:
                t = tracks[actor["id"]]
                if (t["kind"] not in ("truck", "car", "bus") or t["ageS"] > .21 or
                        t["relativeRightMps"] is None or t["relativeForwardMps"] is None):
                    continue
                shape = actor["observedFootprint"]
                vel = t["relativeRightMps"], t["relativeForwardMps"] + speed
                projection = motion_features(shape, vel, scene["lane"], bool(near or scene["crosswalk"]))
                if not projection:
                    continue
                features, _, slope = projection
                x, z = shape["center"]
                candidates = sorted((math.dist((x,z),a["center"]), a["actorId"], a["center"]) for a in ref["actors"]
                                    if a["kind"] in ("truck","car","bus","van") and a["actorId"] in future)
                if not candidates or candidates[0][0] > 1.7 or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<.7):
                    continue
                _, key, (ax, az) = candidates[0]
                fx, fz = future[key]["center"]
                mx = dx + math.cos(heading)*fx + math.sin(heading)*fz - ax
                mz = dz - math.sin(heading)*fx + math.cos(heading)*fz - az
                if math.hypot(mx, mz) < 36:
                    yield [*features, mx - slope*mz]


def fit(corpus, output):
    output.mkdir(parents=True, exist_ok=True)
    def samples(seed):
        path = output / f"motion-{seed}.npy"
        if not path.exists():
            values = np.array(list(observations(corpus, seed)))
            np.save(path, values)
        return np.load(path)
    train = np.concatenate([samples(seed) for seed in (8421, 17389)])
    x, y = train[:, :-1], train[:, -1]
    fit = least_squares(lambda w: x @ w - y, np.zeros(x.shape[1]), loss="soft_l1", f_scale=.35)
    if not fit.success:
        raise ValueError(fit.message)
    coef = fit.x.round(6)
    def errors(data):
        error = data[:, :-1] @ coef - data[:, -1]
        before = data[:, 0] - data[:, -1]
        return dict(count=len(data), rawLateralMAE=float(abs(before).mean()),
                    learnedLateralMAE=float(abs(error).mean()), p95=float(np.percentile(abs(error),95)))
    report = dict(trainingSeeds=[8421,17389], validationSeed=29443,
                  weights=coef.tolist(), train=errors(train), validation=errors(samples(29443)))
    dump(output / "motion.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fit(args.corpus, args.output)
