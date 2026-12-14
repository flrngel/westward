"""Fit velocity to the motion of independently matched, aligned lead vehicles."""

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from decision_dataset import dump, rows
from sklearn.ensemble import HistGradientBoostingRegressor

from drivers.local_vision.cruise import VisualLead
from drivers.local_vision.lead_history import LeadHistory, predict
from drivers.local_vision.lead_velocity import predictors, velocity
from drivers.local_vision.optical_expansion import OpticalExpansion, calibrated


def examples(root, seed):
    m = json.loads((root / str(seed) / "sections.json").read_text())
    for seg in m["segments"]:
        p = root / seg["directory"]
        cam = OpticalExpansion()
        rng = VisualLead()
        prev = LeadHistory()
        stack = deque(maxlen=4)
        for row, ref in zip(
            rows(p / "drive.jsonl"), rows(p / "episodes/evaluator-traffic.jsonl"), strict=True
        ):
            assert row["observationFrame"] == ref["frame"]
            obs = row["observation"]
            bus = obs["vehicle"]
            v = obs["vision"]
            ego = bus["wheelSpeedMps"]
            now = ref["frame"] / 60
            a, b = v["mainLead"], v["wideLead"]
            raw = min(v["rangeSources"].values(), default=None)
            g, s = rng.update(now, raw, ego)
            fe = predictors(obs["surround"]["tracks"], a, b, g, ego, s)
            if fe:
                s = velocity(fe)
            window = prev.update(now, bus, a, b, fe, s, v["rearBrakeFaces"])
            if window:
                s = predict(window)
            feat = cam.observe(
                bus, a, b, g, s, v["rearBrakeFaces"] or v["trackedRearPanel"] or v["rearLampHousings"]
            )
            stack.append((feat, ref, row["samples"]))
            if len(stack) < 4:
                continue
            f, truth, _ = stack[0]
            if f is None:
                continue
            nearest = []
            for a in truth["actors"]:
                x, z = a["center"]
                ang = math.radians(a["axisDeg"])
                cs = math.cos(ang)
                sn = abs(math.sin(ang))
                if cs < 0.87 or abs(x) > 1.8 or z < 2.5 or a["kind"] not in ("car", "van", "bus", "truck"):
                    continue
                gap = z - 0.5 * (cs * a["lengthM"] + sn * a["widthM"]) - 2.33
                nearest.append((gap, a["actorId"], z))
            if not nearest:
                continue
            gap, uid, z = min(nearest)
            if abs(gap - f[1]) > max(1.35, 0.20 * gap):
                continue
            a = next((b for b in ref["actors"] if b["actorId"] == uid), None)
            if a is None:
                continue
            dz = yaw = 0.0
            for _, _, s in list(stack)[1:]:
                for q in s:
                    yaw += math.radians(q["yawRateDegS"]) / 60
                    dz += math.cos(yaw) * q["wheelSpeedMps"] / 60
            x1, z1 = a["center"]
            target = (dz + math.cos(yaw) * z1 - math.sin(yaw) * x1 - z) / 0.6
            if -0.4 < target < 32:
                yield [*f, max(0.0, target)]


def fit(root, out):
    out.mkdir(exist_ok=True, parents=True)

    def samples(seed):
        p = out / f"expansion-{seed}.npy"
        if not p.exists():
            np.save(p, np.asarray(list(examples(root, seed))))
        v = np.load(p)
        print(seed, v.shape, flush=True)
        return v

    tr = np.vstack([samples(k) for k in (8421, 17389)])
    va = samples(29443)
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.43,
        learning_rate=0.1,
        max_iter=100,
        min_samples_leaf=18,
        max_leaf_nodes=20,
        early_stopping=False,
        random_state=28,
    ).fit(tr[:, :-1], tr[:, -1])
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
    (out / "optical_expansion.json").write_text(json.dumps(forest, separators=(",", ":")) + "\n")
    report = {"trainingSeeds": [8421, 17389], "validationSeed": 29443}
    for name, v in [("train", tr), ("validation", va)]:
        z = v[:, -1]
        base = v[:, 2]
        y = np.array([calibrated(x[:-1], forest) for x in v])

        def metric(x, z=z):
            return {
                "mae": float(abs(x - z).mean()),
                "stoppedOverTwo": int(sum((z < 0.3) & (x > 2))),
                "underByFour": int(sum(x < z - 4)),
                "overByFour": int(sum(x > z + 4)),
            }

        report[name] = {
            "rows": len(y),
            "baseline": metric(base),
            "learned": metric(y),
            "raised": int(sum(y > base + 0.1)),
            "reduced": int(sum(y < base - 0.1)),
        }
    print(report)
    dump(out / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    fit(**vars(parser.parse_args()))
