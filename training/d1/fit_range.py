"""Fit cross-camera support for noisy unassociated monocular ranges."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from decision_dataset import rows, dump
from drivers.local_vision.range_quality import features, probability, eligible, MOTORS


def examples(corpus, seed):
    manifest = json.loads((corpus / str(seed) / "sections.json").read_text())
    for seg in manifest["segments"]:
        folder = corpus / seg["directory"]
        history = []
        for step, truth in zip(rows(folder / "drive.jsonl"), rows(folder / "episodes/evaluator-traffic.jsonl"), strict=True):
            if step["observationFrame"] != truth["frame"]:
                raise ValueError("Unaligned observations")
            obs = step["observation"]
            vision = obs["vision"]
            gap = 100
            for a in truth["actors"]:
                x, z = a["center"]
                theta = math.radians(a["axisDeg"])
                s, c = abs(math.sin(theta)), abs(math.cos(theta))
                side = (c*a["widthM"] + s*a["lengthM"])/2
                along = (s*a["widthM"] + c*a["lengthM"])/2
                if abs(x) <= 1.4 + side and z + along >= 0:
                    gap = min(gap, max(0, z - along - 2.33))
            for wide in (False, True):
                obj, other = (vision[k] for k in (("wideLead", "mainLead") if wide else ("mainLead", "wideLead")))
                if not obj or obj["kind"] not in MOTORS or obj["gapM"] < 6 or "trackId" in obj:
                    continue
                label = int(gap > obj["gapM"] + max(5, obj["gapM"]*.38))
                bands = step["modelInput"]["road"]["forwardStripSurface"]
                speed = obs["vehicle"]["wheelSpeedMps"]
                yield [*features(obj, other, obs["surround"]["tracks"], wide, bands, speed, history), gap, label]
            history = [*history[-3:], min(vision["rangeSources"].values(), default=None)]


def portable(fit, threshold):
    trees = []
    for (tree,) in fit.estimators_:
        t = tree.tree_
        trees.append([[int(k), round(float(t.threshold[i]), 7), int(t.children_left[i]), int(t.children_right[i])]
                      if k >= 0 else [round(float(t.value[i,0,0]*fit.learning_rate), 8)] for i,k in enumerate(t.feature)])
    a, b = fit.init_.class_prior_
    return dict(bias=float(math.log(b/a)), trees=trees, threshold=threshold)


def train(corpus, out):
    out.mkdir(exist_ok=True, parents=True)
    def samples(seed):
        path = out / f"mono-{seed}.npy"
        if not path.exists():
            np.save(path, np.array(list(examples(corpus, seed))))
        return np.load(path)
    train = np.concatenate([samples(seed) for seed in (8421, 17389)])
    validation = samples(29443)
    fit = GradientBoostingClassifier(n_estimators=75, learning_rate=.13, min_samples_leaf=18, max_depth=3,
                                     random_state=8).fit(train[:,:-2],train[:,-1])
    model = portable(fit, .90)
    (out / "range_quality.json").write_text(json.dumps(model, separators=(",",":")) + "\n")
    report = dict(trainingSeeds=[8421, 17389], validationSeed=29443, threshold=model["threshold"])
    for split, data in (("train", train), ("validation", validation)):
        pred = np.array([probability(model, x) for x in data])
        exact = fit.predict_proba(data[:,:-2])[:,1]
        if ((pred >= model["threshold"]) != (exact >= model["threshold"])).any():
            raise ValueError("Exported decisions differ")
        mask = (pred >= model["threshold"]) & np.array([eligible(x) for x in data])
        y = data[:,-1] > 0
        report[split] = dict(samples=len(data), provisional=int(mask.sum()), shortByMargin=int(sum(mask & y)),
                             other=int(sum(mask & ~y)), nearerThan15m=int(sum(mask & (data[:,-2]<15))))
    dump(out / "range-audit.json", report)
    print(json.dumps(report))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    train(args.corpus,args.out)
