"""Learn optical following velocity from short, aligned camera track histories."""
import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from drivers.local_vision.lead_velocity import predictors, estimate
from decision_dataset import rows, dump


def observations(root, seed):
    for seg in json.loads((root / str(seed) / "sections.json").read_text())["segments"]:
        folder = root / seg["directory"]
        history = deque(maxlen=4)
        for step, truth in zip(rows(folder / "drive.jsonl"), rows(folder / "episodes/evaluator-traffic.jsonl"), strict=True):
            if step["observationFrame"] != truth["frame"]:
                raise ValueError("Unaligned observations")
            history.append((step, truth))
            if len(history) != 4:
                continue
            first, ref = history[0]
            obs = first["observation"]
            ego = obs["vehicle"]["wheelSpeedMps"]
            v = obs["vision"]
            if v["closingMps"] is None:
                continue
            features = predictors(obs["surround"]["tracks"], v["mainLead"], v["wideLead"],
                                  v["frontGapM"], ego, max(0., ego-v["closingMps"]))
            if not features:
                continue
            vehicles = []
            for actor in ref["actors"]:
                x,z = actor["center"]
                yaw = math.radians(actor["axisDeg"])
                if (actor["kind"] not in ("car","truck","bus","van") or abs(x)>2.1
                        or z<2 or math.cos(yaw)<.9):
                    continue
                gap = z - actor["lengthM"]/2 - 2.33
                vehicles.append((gap, actor["actorId"], z))
            if not vehicles:
                continue
            gap, key, z = min(vehicles)
            if abs(gap-v["frontGapM"]) > max(1.4, gap*.22):
                continue
            target = next((a for a in truth["actors"] if a["actorId"] == key), None)
            if not target:
                continue
            yaw = dz = 0.
            for record, _ in list(history)[1:]:
                for sample in record["samples"]:
                    yaw += math.radians(sample["yawRateDegS"])/60
                    dz += math.cos(yaw)*sample["wheelSpeedMps"]/60
            fx, fz = target["center"]
            speed = (dz + math.cos(yaw)*fz - math.sin(yaw)*fx - z)/.6
            if -.5 <= speed < 32:
                yield [*features, max(0., speed)]


def fit(corpus, out, moving=False):
    out.mkdir(exist_ok=True, parents=True)
    def data(seed):
        path = out / f"lead-{seed}.npy"
        if not path.exists():
            np.save(path, np.asarray(list(observations(corpus, seed))))
        return np.load(path)
    train = np.concatenate([data(seed) for seed in (8421,17389)])
    val = data(29443)
    model = GradientBoostingRegressor(loss="quantile", alpha=.40 if moving else .35, learning_rate=.12,
        n_estimators=120 if moving else 64, min_samples_leaf=14, max_depth=4 if moving else 3,
        random_state=32).fit(train[:, :-1],train[:, -1])
    forest = dict(bias=float(model.init_.constant_[0,0]), trees=[])
    for (tree,) in model.estimators_:
        t = tree.tree_
        forest["trees"].append([[int(k),round(float(t.threshold[i]), 7),int(t.children_left[i]),int(t.children_right[i])]
                               if k >= 0 else [round(float(t.value[i,0,0]*model.learning_rate), 8)]
                               for i,k in enumerate(t.feature)])
    (out/("moving_lead.json" if moving else "lead_velocity.json")).write_text(json.dumps(forest,separators=(",",":"))+"\n")
    report = dict(trainingSeeds=[8421,17389], validationSeed=29443)
    for split, records in (("train",train), ("validation",val)):
        raw, observed, expected = records[:,0], records[:,1], records[:,-1]
        pred = np.array([estimate(forest, row) for row in records])
        speed = np.where((observed < .6) | (records[:,11] > .3) | (records[:,6]>1.6),
                         np.minimum(raw,np.maximum(0.,observed)), np.clip(pred,0,np.maximum(raw,observed)))
        if moving:
            original = Path(__file__).resolve().parents[2] / "drivers/local_vision/lead_velocity.json"
            base = json.loads(original.read_text())
            old = np.array([estimate(base, row) for row in records])
            baseline = np.where((observed < .6) | (records[:,11] > .3) | (records[:,6]>1.6),
                                np.minimum(raw,np.maximum(0.,observed)), np.clip(old,0,np.maximum(raw,observed)))
            speed = np.where((baseline >= 2.5) & (observed >= 2.5) & (raw > 2.),
                             np.minimum(speed,baseline+1.5), baseline)
            raw = baseline
        def stats(x):
            return dict(mae=float(abs(expected-x).mean()), stoppedOverTwo=int(sum((expected<.3)&(x>2))),
                        underByFive=int(sum(x < expected-5)), overByFive=int(sum(x > expected+5)))
        report[split] = dict(samples=len(records), before=stats(raw), learned=stats(speed))
    print(json.dumps(report))
    dump(out/"report.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--moving", action="store_true")
    args = parser.parse_args()
    fit(args.corpus,args.output,args.moving)
