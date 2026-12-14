"""Learn a three-second reachable motion proposal from measured independent teacher commutes."""

import argparse, json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from demonstration_seeds import splits
from drivers.local_vision.learned_preview import (
    reference,
    features,
    rollout,
    base_curve,
)
from teacher_queue_returns import sha


def data(corpus):
    sets = {}
    for part, ss in splits(True).items():
        rows = []
        for seed in ss:
            folder = corpus / f"camera-{seed}"
            tape = corpus / f"{seed}-source.jsonl"
            receipt = json.loads((corpus / f"{seed}-browser-receipt.json").read_text())
            if (
                not receipt["reachedGoal"]
                or receipt["incident"]
                or sha(tape) != receipt["sourceTapeSHA256"]
            ):
                raise ValueError("Unverified demonstration")
            for line in (folder / "envelope.jsonl").open():
                r = json.loads(line)
                st = r["state"]
                p = reference(r["options"])
                if p is None:
                    continue
                x = features(st, p)
                if x is None:
                    continue
                z = np.asarray(r["source"]["arc"])
                v = st["vehicle"]
                v0 = v["wheelSpeedMps"]
                rack = v["rackDeg"]
                if z.shape != (15, 3) or (z[:, 2] < -0.05).any():
                    continue
                limit = st["navigation"]["limitMph"] * 0.44704
                goals = z[[2, 7, 14], 2]
                offsets = (-0.56, -0.28, 0.0, 0.28, 0.56)
                tests = []
                for off in offsets:
                    sim = rollout(
                        p["path"], off, v0, goals, rack, limit, measured=z[:, 2]
                    )
                    tests.append(np.mean(abs(sim[:, 0] - z[:, 0])) + 0.06 * abs(off))
                label = np.r_[goals - v0, offsets[int(np.argmin(tests))]]
                expert_only_error = min(
                    float(np.linalg.norm(base_curve(a) - z[:, :2], axis=1).mean())
                    for a in r["options"]
                    if a["allowed"]
                )
                rows.append(
                    (
                        x,
                        label,
                        v0,
                        rack,
                        limit,
                        p,
                        r,
                        z,
                        expert_only_error,
                        (seed, r["frame"]),
                    )
                )
        sets[part] = rows
    return sets


def evaluate(rows, model):
    pred = model.predict(np.stack([r[0] for r in rows]))
    base = []
    improve = []
    lat = []
    offers = []
    negative = []
    zs = []
    for (x, y, v0, rack, limit, p, r, z, e, loc), out in zip(rows, pred, strict=True):
        predicted = rollout(
            p["path"],
            np.clip(out[3], -0.56, 0.56),
            v0,
            np.clip(v0 + out[:3], 0, limit),
            rack,
            limit,
        )
        ade = float(np.linalg.norm(predicted[:, :2] - z[:, :2], axis=1).mean())
        base.append(e)
        improve.append(e - ade)
        lat.append(abs(predicted[-1, 0] - z[-1, 0]))
        zs.append((z[-1, 1], predicted[-1, 1]))
        progress = max(a["timed"][-1][2] for a in r["options"])
        if predicted[-1, 1] > progress + 1:
            offers.append(
                dict(
                    seed=loc[0],
                    frame=loc[1],
                    old=round(e, 3),
                    new=round(ade, 3),
                    gainedForwardM=round(predicted[-1, 1] - progress, 3),
                    teacherEndpointM=round(float(z[-1, 1]), 3),
                    proposalEndpointM=round(float(predicted[-1, 1]), 3),
                    offset=round(float(out[3]), 3),
                )
            )
        if z[-1, 1] < 0.5 and predicted[-1, 1] > 1.5:
            negative.append(loc)
    return dict(
        n=len(rows),
        oracleOriginalADE=round(float(np.mean(base)), 3),
        proposalADE=round(float(np.mean(base) - np.mean(improve)), 3),
        bestWithProposalADE=round(
            float(np.mean(base) - np.mean(np.maximum(improve, 0))), 3
        ),
        proposalBetterByHalfMeter=int(sum(v > 0.5 for v in improve)),
        medianLateralEndpointError=round(float(np.median(lat)), 3),
        extraProgress=len(offers),
        closerExtraProgress=sum(v["old"] > v["new"] + 0.5 for v in offers),
        departedStoppedTeacher=len(negative),
    ), offers


def fit(corpus, out):
    import joblib

    out.mkdir(parents=True, exist_ok=True)
    ds = data(corpus)
    tr = ds["train"]
    xx = np.stack([r[0] for r in tr])
    y = np.stack([r[1] for r in tr])
    probs = {}
    best = None
    for leaf in (4, 12, 24):
        model = ExtraTreesRegressor(
            n_estimators=64,
            max_depth=12,
            min_samples_leaf=leaf,
            random_state=245,
            n_jobs=1,
        ).fit(xx, y)
        res, _ = evaluate(ds["validation"], model)
        probs[leaf] = res
        if not best or res["proposalADE"] < best[0]:
            best = (res["proposalADE"], leaf, model)
    _, leaf, model = best
    outcomes = {}
    for part in ("validation", "test"):
        res, offers = evaluate(ds[part], model)
        outcomes[part] = res
        (out / f"{part}-options.json").write_text(json.dumps(offers))
    joblib.dump(model, out / "preview.joblib")
    rep = dict(
        train=len(tr),
        selection=probs,
        chosenLeaf=leaf,
        **outcomes,
        promotion="Requires full physical sweep, checked native D1 choice and closed-loop driving.",
    )
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print(rep["validation"], rep["test"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "out"):
        p.add_argument(k, type=Path)
    fit(**vars(p.parse_args()))
