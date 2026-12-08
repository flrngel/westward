"""Fit lateral drift to one-second outcomes on separate historical traffic seeds."""

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np


from decision_dataset import rows, dump
from drivers.local_vision.oncoming import predictors, reference, estimate
from sklearn.ensemble import GradientBoostingRegressor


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
                projection = predictors(shape, *vel, scene["lane"], bool(near or scene["crosswalk"]))
                if not projection:
                    continue
                features = projection
                x, z = shape["center"]
                candidates = sorted((math.dist((x,z),a["center"]), a["actorId"], a["center"]) for a in ref["actors"]
                                    if a["kind"] in ("truck","car","bus","van") and a["actorId"] in future)
                if not candidates or candidates[0][0] > min(5., 1.35 + z*.1) or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<.7):
                    continue
                _, key, (ax, az) = candidates[0]
                fx, fz = future[key]["center"]
                mx = dx + math.cos(heading)*fx + math.sin(heading)*fz - ax
                mz = dz - math.sin(heading)*fx + math.cos(heading)*fz - az
                if math.hypot(mx, mz) < 36:
                    pose = reference(scene["lane"], az + mz)
                    if pose:
                        yield [*features, ax + mx - pose[0]]



def fit(corpus, out):
    out.mkdir(exist_ok=True, parents=True)
    def samples(seed):
        path = out / f"opposing-{seed}.npy"
        if not path.exists():
            np.save(path, np.array(list(observations(corpus, seed))))
        return np.load(path)
    train = np.concatenate([samples(seed) for seed in (8421,17389)])
    val = samples(29443)
    model = GradientBoostingRegressor(loss="quantile", alpha=.955, learning_rate=.13, n_estimators=72,
        min_samples_leaf=20, max_depth=3, random_state=32).fit(train[:, :-1],train[:, -1])
    forest = dict(bias=float(model.init_.constant_[0,0]), trees=[])
    for (tree,) in model.estimators_:
        t = tree.tree_
        forest["trees"].append([[int(k),round(float(t.threshold[i]), 7),int(t.children_left[i]),int(t.children_right[i])]
                               if k >= 0 else [round(float(t.value[i,0,0]*model.learning_rate), 8)]
                               for i,k in enumerate(t.feature)])
    (out/"oncoming.json").write_text(json.dumps(forest, separators=(",",":")) + "\n")
    report = dict(trainingSeeds=[8421,17389], validationSeed=29443)
    for split, rows in (("train",train), ("validation",val)):
        pred = np.array([estimate(forest, x) for x in rows])
        actual = rows[:, -1]
        linear = rows[:,0] + rows[:,1]
        enabled = ~(((rows[:,3]<12)&(rows[:,0]>-2.6)) | ((rows[:,1]>.8)&(rows[:,2]<-6)&(rows[:,5]>=2)))
        chosen = np.where(enabled, rows[:,0]+np.clip(pred-rows[:,0],-1.4,1.4), linear)
        def stats(value):
            return dict(mae=float(abs(value-actual).mean()),
                        falseIntrusion=int(sum((abs(value)<2.15)&(abs(actual)>2.5))),
                        missedIntrusion=int(sum((abs(value)>2.5)&(abs(actual)<2.15))))
        report[split] = dict(count=len(rows), linear=stats(linear), learned=stats(chosen))
    print(json.dumps(report))
    dump(out/"results.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fit(args.corpus, args.output)
