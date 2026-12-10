"""Fit native D1 pace preferences using reproducible passage times up to 190 seconds after a decision."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import fit_action_values as v
import numpy as np
from fit_seed_consensus import predict
from safetensors.numpy import save_file

from drivers.local_vision.action_values import CONSENSUS_SCHEMA, FILE
from drivers.local_vision.maneuver_head import ManeuverAdapter

SPLITS = ("train", "validation", "test")
COHORTS = {
    "native": ((93113, 95003, 97007, 99013), (101009, 103001), (105019, 107021)),
    "reactive": ((17011, 19913, 23203, 26003), (28607, 31469), (34403, 37813)),
}


def build(source, tails, out, domain):
    out.mkdir(parents=True, exist_ok=True)
    sets = {k: [] for k in SPLITS}
    for e in sorted(source.glob("*/episode.json")):
        meta = json.loads(e.read_text())
        seed = meta["seed"]
        split = next(
            k for k, ss in zip(SPLITS, COHORTS[domain], strict=True) if seed in ss
        )
        for idx in meta["cases"][:2]:
            ep = e.parent / f"{idx:03}"
            x = json.loads((ep / "choice.json").read_text())
            rec = json.loads(
                (tails / e.parent.name / ep.name / "tail.json").read_text()
            )
            if (
                rec["seed"],
                rec["section"],
                rec["frame"],
                rec["pixels"],
                rec["cameraSHA256"],
            ) != (seed, x["section"], x["frame"], x["pixels"], x["cameraSHA256"]):
                raise ValueError("Different source camera or decision")
            if not rec["matched"] or rec["outcome"] is None:
                continue
            if (
                rec["clockSecondsAfterDecision"] != 190
                or len(x["menu"]) != 2
                or x["menu"][0] != "yield"
            ):
                raise ValueError("Unexpected decision horizon or menu")
            t = rec["outcome"]
            dt = float(t["timeSavedS"])
            dx = float(t["finalDistanceChangeM"])
            if t["bothAtGoal"]:
                arcs = rec["arms"]
                dt = (arcs["yield"]["frames"] - arcs[x["menu"][1]]["frames"]) / 60
                direction = abs(dt) >= 1
            else:
                direction = abs(dt) >= 1 and abs(dx) >= 6 and np.sign(dt) == np.sign(dx)
            neutral = abs(dt) < 0.4 and abs(dx) < 1
            if not direction and not neutral:
                kind = "conflicting outcomes"
            elif neutral:
                kind = "equivalent completion"
            else:
                kind = "delayed advantage"
            y = {
                "label": x["menu"][1] if dt >= 0 else "yield",
                "reason": kind,
                "weight": min(2.5, max(0.55, abs(dt) / 4)) if direction else 1.0,
                "timeSavedS": dt,
                "finalDistanceChangeM": dx,
                "bothAtGoal": t["bothAtGoal"],
                "passageGainS": dt if direction else 0.0,
            }
            sets[split].append({"input": x, "target": y})
    for k, records in sets.items():
        (out / (k + ".jsonl")).write_text(
            "".join(json.dumps(z) + "\n" for z in records)
        )
    return sets


def results(rows, split, w, strength):
    z = {
        "seconds": 0.0,
        "metres": 0.0,
        "changes": 0,
        "gains": 0,
        "newLosses": 0,
        "unknownChanges": 0,
        "neutralChanges": 0,
        "seeds": set(),
    }
    for r in rows[split]:
        a = r["names"][int(np.argmax(r["p"]))]
        b = r["names"][int(np.argmax(predict(r, w, strength)))]
        if a == b:
            continue
        z["changes"] += 1
        y = r["y"]
        factor = int(b != "yield") - int(a != "yield")
        if y["reason"] == "conflicting outcomes":
            z["unknownChanges"] += 1
            continue
        if y["reason"] == "equivalent completion":
            z["neutralChanges"] += 1
            continue
        dt = factor * y["timeSavedS"]
        dx = factor * y["finalDistanceChangeM"]
        z["seconds"] += dt
        z["metres"] += dx
        z["gains"] += int(dt >= 1)
        z["newLosses"] += int(dt <= -1)
        if dt >= 1:
            z["seeds"].add(r["loc"][0])
    z["seeds"] = sorted(z["seeds"])
    return z


def run(native, reactive, tails, physical, media, anchor, west, ref, out):
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    for name, root in (("native", native), ("reactive", reactive)):
        folder = out / name
        build(root, tails / name, folder, name)
        sets[name] = v.demonstrations.extract(root, folder)
    sets.update(physical=v.extract(media, physical), anchors=v.anchors(anchor, west))
    base = ManeuverAdapter(ref)
    rows, rep = v.transform(sets, base)
    seeds = [
        {r["loc"][0] for k, sub in rows.items() if k != "anchors" for r in sub[s]}
        for s in SPLITS
    ]
    if any(
        61583 in ss or any(ss & ss2 for ss2 in seeds[i + 1 :])
        for i, ss in enumerate(seeds)
    ):
        raise ValueError("Scored or overlapping traffic")
    order = sorted(seeds[0])
    np.random.default_rng(158023).shuffle(order)
    group = [order[i::5] for i in range(5)]

    def source(k, g):
        ss = [r for r in rows[k]["train"] if r["loc"][0] not in g]
        if k in COHORTS:
            ss = [r for r in ss if r["y"]["reason"] != "conflicting outcomes"]
        return v.comparisons(ss, k == "anchors", realized_returns=False)

    # Equal domain budgets for native and reactive tails. The original
    # measured safety choices and reference retention keep separate budgets.
    def fit(g, reg):
        pairs = {
            "demo": source("native", g),
            "loop0": source("reactive", g),
            "physical": source("physical", g),
            "anchors": source("anchors", g),
        }
        return v.solve(pairs, 0.15, reg)

    def metrics(split, w, strength):
        checks = v.measure(
            {k: rows[k] for k in ("physical", "anchors")},
            split,
            w,
            strength,
            predictor=predict,
        )
        times = {k: results(rows[k], split, w, strength) for k in COHORTS}
        clean = (
            checks["anchors"]["anchorsLost"] == 0
            and all(
                v["newDanger"] == 0 and v["meters"] >= -0.5
                for k, v in checks.items()
                if k != "anchors"
            )
            and all(z["newLosses"] == z["unknownChanges"] == 0 for z in times.values())
        )
        gain = sum(z["seconds"] for z in times.values())
        metres = sum(z["metres"] for z in times.values())
        return {
            "checks": checks,
            "passage": times,
            "seconds": gain,
            "metres": metres,
            "retained": clean,
        }

    report = {
        "eligibleForNativeComparison": False,
        "independentImprovement": False,
        "validationSearch": [],
        "omittedSeeds": group,
        "measured": {k: {s: len(sub[s]) for s in SPLITS} for k, sub in rows.items()},
    }
    best = None
    for reg in (0.008, 0.03, 0.09):
        w = np.stack([fit(g, reg) for g in group])
        for strength in (0.28, 0.7, 1.0):
            z = metrics("validation", w, strength)
            report["validationSearch"].append(
                {"reg": reg, "strength": strength, "result": z}
            )
            key = (z["seconds"], z["metres"], -strength, reg)
            if (
                z["retained"]
                and z["seconds"] >= 1.5
                and z["metres"] >= 6
                and (best is None or key > best[0])
            ):
                best = key, w.copy(), strength, reg
    if best:
        _, w, strength, reg = best
        z = metrics("test", w, strength)
        report.update(
            selected=[reg, strength],
            independent=z,
            independentImprovement=z["retained"]
            and z["seconds"] >= 1.5
            and z["metres"] >= 6,
            eligibleForNativeComparison=z["retained"]
            and z["seconds"] >= 0
            and z["metres"] >= 0,
        )
        if report["eligibleForNativeComparison"]:
            ck = out / "checkpoint"
            ck.mkdir(exist_ok=True)
            parent = ck / "maneuver-head.safetensors"
            shutil.copy2(ref / parent.name, parent)
            save_file(
                {
                    k: np.ascontiguousarray(a)
                    for k, a in {
                        **rep,
                        "weight": w,
                        "strength": np.array([strength]),
                    }.items()
                },
                ck / FILE,
                metadata={
                    "schema": CONSENSUS_SCHEMA,
                    "parent": hashlib.sha256(parent.read_bytes()).hexdigest(),
                },
            )
            model = ManeuverAdapter(ck)
            n = 0
            for sub in rows.values():
                for split in ("validation", "test"):
                    for r in sub[split]:
                        np.testing.assert_allclose(
                            model.predict(r["names"], *r["raw"]),
                            predict(r, w, strength),
                            rtol=1e-8,
                        )
                        n += 1
            report["verifiedAfterReload"] = n
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in (
        "native",
        "reactive",
        "tails",
        "physical",
        "media",
        "anchor",
        "west",
        "ref",
        "out",
    ):
        p.add_argument(a, type=Path)
    run(**vars(p.parse_args()))
