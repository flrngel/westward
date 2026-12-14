"""Use offline footprint and future motion labels to calibrate visual following pace."""

import json, math, sys
from pathlib import Path
from collections import deque
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from decision_dataset import rows, traffic
from drivers.local_vision.cruise import VisualLead, following_target
from drivers.local_vision.lead_history import LeadHistory, predict
from drivers.local_vision.lead_velocity import predictors, velocity
from drivers.local_vision.car_following import FollowObservations, inputs, pace


def clearance(a):
    x, z = a["center"]
    yaw = math.radians(a["axisDeg"])
    w, l = a["widthM"] / 2, a["lengthM"] / 2
    aside = w * abs(math.cos(yaw)) + l * abs(math.sin(yaw))
    along = l * abs(math.cos(yaw)) + w * abs(math.sin(yaw))
    return (
        max(0.0, z - along - 2.33)
        if abs(x) < 1.28 + aside and z + along >= 0
        else math.inf
    )


def velocity_of(a, future, dz, h):
    m = next((v for v in future["actors"] if v["actorId"] == a["actorId"]), None)
    if not m:
        return None
    x, z = m["center"]
    return max(
        0.0, min(32, (dz - math.sin(h) * x + math.cos(h) * z - a["center"][1]) / 0.8)
    )


def extract(root, seed):
    manifest = json.load(open(root / str(seed) / "sections.json"))
    for seg in manifest["segments"]:
        p = root / seg["directory"]
        rng = VisualLead()
        lh = LeadHistory()
        flow = FollowObservations()
        records = deque(maxlen=5)
        for r, ref in zip(
            rows(p / "drive.jsonl"),
            rows(p / "episodes/evaluator-traffic.jsonl"),
            strict=True,
        ):
            if ref["frame"] != r["observationFrame"]:
                raise ValueError("Unaligned driving exposure")
            now = ref["frame"] / 60
            obs = r["observation"]
            b = obs["vehicle"]
            m = b["wheelSpeedMps"]
            v = obs["vision"]
            tracks = obs["surround"]["tracks"]
            a, d = v["mainLead"], v["wideLead"]
            lamps = (
                v["rearBrakeFaces"] or v["rearLampHousings"] or v["trackedRearPanel"]
            )
            raw = min(v["rangeSources"].values(), default=None)
            gap, s = rng.update(now, raw, m)
            f = predictors(tracks, a, d, gap, m, s)
            if f:
                s = velocity(f)
            l = lh.update(now, b, a, d, f, s, v["rearBrakeFaces"])
            if l:
                s = predict(l)
            if v["occludedGapM"] is not None and (
                gap is None or gap > v["occludedGapM"]
            ):
                gap, s = v["occludedGapM"], 0.0
            cap = obs["routeEstimate"]["curveSpeedMph"] * 0.44704
            nom = (
                following_target(cap, m, s, gap)
                if gap is not None and s is not None
                else cap
            )
            v = dict(v, frontGapM=gap, closingMps=None if s is None else m - s)
            w = flow.observe(b, v, tracks, r["roadScene"]["map"]["cameraSurfaceBands"])
            feat = inputs(w, cap, nom)
            if lamps:
                feat = None
            records.append((feat, ref, r["samples"]))
            if len(records) < 5:
                continue
            q, truth, _ = records[0]
            if q is None or abs(q[38]) > 8:
                continue
            ego, cap, nom = q[0], q[-2], q[-1]
            risk = traffic(truth)
            if risk.person < 38 or any(
                -3 < a["center"][1] < 34
                and abs(a["center"][0]) < 4
                and a["kind"] not in ("car", "truck", "bus", "van")
                for a in truth["actors"]
            ):
                continue
            lead = min(
                ((clearance(a), i) for i, a in enumerate(truth["actors"])),
                default=(100.0, -1),
            )
            if lead[0] > 34:
                g, vs = 34.0, 0.0  # beyond the covered road is unknown
            else:
                g, i = lead
                a = truth["actors"][i]
                if (
                    abs(math.sin(math.radians(a["axisDeg"]))) > 0.35
                    or math.cos(math.radians(a["axisDeg"])) < 0
                ):
                    continue
                dz = h = 0.0
                for _, _, samples in list(records)[1:]:
                    for s in samples:
                        yaw = math.radians(s["yawRateDegS"]) / 60
                        dz += s["wheelSpeedMps"] * math.cos(h + yaw / 2) / 60
                        h += yaw
                vs = velocity_of(a, ref, dz, h)
                if vs is None:
                    continue
            target = following_target(cap, ego, vs, g)
            yield [*q, g, vs, target]


def fit(root, out):
    out.mkdir(exist_ok=True, parents=True)

    def get(seed):
        p = out / f"follow-{seed}.npy"
        if not p.exists():
            np.save(p, np.array(list(extract(root, seed)), dtype=np.float32))
        a = np.load(p)
        print(seed, a.shape, flush=True)
        return a

    t = np.concatenate((get(8421), get(17389)))
    v = get(29443)
    # When the reference sees no body within 34 m, it only supplies a
    # lower bound. Do not train a needless slowdown beyond its coverage.
    for group in (t, v):
        no_lead = group[:, -3] >= 34
        group[no_lead, -1] = np.maximum(group[no_lead, -1], group[no_lead, -4])
    y = t[:, -1] - t[:, -4]
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.45,
        max_iter=85,
        min_samples_leaf=22,
        max_leaf_nodes=18,
        random_state=41,
        early_stopping=False,
    ).fit(t[:, :-3], y, sample_weight=np.where(np.abs(y) > 1, 1.8, 1.0))
    forest = {"bias": float(model._baseline_prediction[0, 0]), "trees": []}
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
    (out / "car_following.json").write_text(
        json.dumps(forest, separators=(",", ":")) + "\n"
    )
    report = {"trainingSeeds": [8421, 17389], "validationSeed": 29443}
    for k, d in [("train", t), ("validation", v)]:
        pred = np.asarray([pace(q[:-3], forest) for q in d])
        nom = d[:, -4]
        goal = d[:, -1]

        def met(a):
            return {
                "mae": float(np.abs(a - goal).mean()),
                "overestimateByTwo": int(sum(a > goal + 2)),
                "underestimateByTwo": int(sum(a < goal - 2)),
                "largePositiveNearStopped": int(
                    sum((d[:, -2] < 0.5) & (d[:, -3] < 14) & (a > goal + 1.5))
                ),
            }

        report[k] = {
            "rows": len(d),
            "base": met(nom),
            "learned": met(pred),
            "up": int(sum(pred > nom + 0.1)),
            "down": int(sum(pred < nom - 0.1)),
        }
    print(report)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    fit(Path(sys.argv[1]), Path(sys.argv[2]))
