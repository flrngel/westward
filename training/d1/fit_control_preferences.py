"""Train the native D1 choice slot on distinguishable physical pedal outcomes."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import fit_action_values as v
import numpy as np
from demonstrated_lanes import coverage
from demonstration_seeds import splits as traffic_splits
from fit_seed_consensus import predict, review_stopped_maneuvers
from safetensors.numpy import save_file

from drivers.local_vision.action_values import CONSENSUS_SCHEMA, FILE
from drivers.local_vision.maneuver_head import ManeuverAdapter


def build(corpus, dataset, whole_route=False):
    dataset.mkdir(exist_ok=True, parents=True)
    registered = traffic_splits(whole_route)
    for split, seeds in registered.items():
        seen = set()
        with (dataset / (split + ".jsonl")).open("w") as out:
            for seed in seeds:
                c = corpus / f"camera-{seed}"
                receipt = json.loads((c / "summary.json").read_text())
                full = json.loads((corpus / f"{seed}-browser-receipt.json").read_text())
                with (corpus / f"{seed}-source.jsonl").open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                if not (
                    receipt["seed"] == full["seed"] == seed
                    and receipt["measuredControlPreferences"]
                    and receipt["teacherOnly"]
                    and receipt["goalSeedExcluded"]
                    and receipt["sourceTapeSHA256"]
                    == full["sourceTapeSHA256"]
                    == digest
                    and full["reachedGoal"]
                    and not full["incident"]
                    and receipt["stats"]["ticks"] == receipt["seconds"] * 5
                ):
                    raise ValueError(
                        "A measured control example needs a complete independent teacher source"
                    )
                if whole_route:
                    _, schedule = coverage(
                        corpus / f"{seed}-source.jsonl",
                        receipt["stats"]["ticks"],
                        focused=True,
                    )
                    if (
                        receipt["seconds"] != full["seconds"]
                        or receipt["sampling"] != "stratified-onboard-events-v1"
                        or receipt["coverage"]["tickMaskSHA256"]
                        != schedule["tickMaskSHA256"]
                        or receipt["stats"]["photos"] != schedule["photos"]
                    ):
                        raise ValueError(
                            "Incomplete registered whole-route camera schedule"
                        )
                count = 0
                for line in (c / "controls.jsonl").open():
                    q = json.loads(line)
                    i = q["input"]
                    y = q["target"]
                    key = (seed, i["frame"])
                    if (
                        key in seen
                        or i["seed"] != seed
                        or i["frame"] != q["audit"]["sourceFrame"]
                        or set(y["compatible"]) & set(y["incompatible"])
                        or not set(y["compatible"] + y["incompatible"])
                        <= set(i["menu"])
                    ):
                        raise ValueError("Duplicate or inconsistent actuator choice")
                    seen.add(key)
                    count += 1
                    out.write(line)
                if count != receipt["stats"].get("control preferences", 0):
                    raise ValueError("Truncated control corpus")


def pairs(rows):
    result = []
    bins = Counter((r["loc"][0], r["loc"][1], r["loc"][2] // 240) for r in rows)
    for r in rows:
        a, p, xx = r["actions"], r["p"][r["idx"]], r["x"]
        yes, no = r["y"]["compatible"], r["y"]["incompatible"]
        loc = r["loc"]
        for name in yes:
            for other in no:
                i, j = a.index(name), a.index(other)
                d = float(np.log(max(1e-8, p[i]) / max(1e-8, p[j])))
                w = 1 / (len(yes) * len(no) * np.sqrt(bins[(*loc[:2], loc[2] // 240)]))
                result.append((xx[i] - xx[j], d, 0.97, w, loc[0]))
    by = Counter()
    for *_, w, k in result:
        by[k] += w
    return [(x, p, y, w / (len(by) * by[k])) for x, p, y, w, k in result]


def gains(rr, w, strength):
    dest = {
        "changed": 0,
        "corrected": 0,
        "regressed": 0,
        "controlErrorReduction": 0.0,
        "indistinguishable": 0,
    }
    for r in rr:
        n = r["names"]
        a = n[np.argmax(r["p"])]
        b = n[np.argmax(predict(r, w, strength))]
        if a == b:
            continue
        y = r["y"]
        dest["changed"] += 1
        dest["corrected"] += int(b in y["compatible"] and a in y["incompatible"])
        dest["regressed"] += int(a in y["compatible"] and b in y["incompatible"])
        dest["controlErrorReduction"] += y["forceError"][a] - y["forceError"][b]
        dest["indistinguishable"] += abs(y["forceError"][a] - y["forceError"][b]) < 0.35
    return dest


def run(
    corpus, out, physical, media, anchor, west, reference, loops, whole_route=False
):
    out.mkdir(exist_ok=True, parents=True)
    dataset = out / "dataset"
    build(corpus, dataset, whole_route)
    base = ManeuverAdapter(reference)
    sets = {
        "controls": v.demonstrations.extract(corpus, dataset),
        "physical": v.extract(media, physical),
        "anchors": v.anchors(anchor, west),
    }
    for i, (c, d) in enumerate(loops):
        sets[f"loop{i}"] = v.extract(c, d)
    rows, rep = v.transform(sets, base)
    domains = {k: z for k, z in rows.items() if k != "controls"}
    splits = [
        {r["loc"][0] for k, sub in rows.items() if k != "anchors" for r in sub[s]}
        for s in ("train", "validation", "test")
    ]
    if any(
        61583 in g or any(g & h for h in splits[i + 1 :]) for i, g in enumerate(splits)
    ):
        raise ValueError("Overlapping or scored traffic")
    seeds = sorted(splits[0])
    np.random.default_rng(169013).shuffle(seeds)

    def fit(group, amount, reg):
        selected = lambda k: [
            r for r in rows[k]["train"] if k == "anchors" or r["loc"][0] not in group
        ]
        dm = {k: v.comparisons(selected(k), k == "anchors") for k in domains}
        dm["demo"] = pairs(selected("controls"))
        return v.solve(dm, amount, reg)

    def grade(split, w, strength):
        ctl = gains(rows["controls"][split], w, strength)
        z = v.measure(domains, split, w, strength, predictor=predict)
        audit = review_stopped_maneuvers(rows["anchors"][split], w, strength)
        if len(audit) != z["anchors"]["anchorsLost"]:
            raise ValueError("Missing retention disagreement")
        retention = not audit or (
            split == "test" and all(v["reason"] != "unresolved" for v in audit)
        )
        safe = (
            all(not a["newDanger"] and a["meters"] >= -0.5 for a in z.values())
            and retention
        )
        success = (
            safe
            and ctl["corrected"] > ctl["regressed"]
            and ctl["controlErrorReduction"] > 1.0
        )
        return {
            "controls": ctl,
            "domains": z,
            "retentionReview": audit,
            "safe": safe,
            "passed": success,
        }

    report = {
        "eligibleForNativeComparison": False,
        "controls": {k: len(a) for k, a in rows["controls"].items()},
        "omittedSeeds": [seeds[i::5] for i in range(5)],
        "validation": [],
    }
    best = None
    for amount in (0.25, 0.48):
        for reg in (0.008, 0.05):
            w = np.stack([fit(group, amount, reg) for group in report["omittedSeeds"]])
            for strength in (0.25, 0.65, 1.0):
                z = grade("validation", w, strength)
                report["validation"].append([amount, reg, strength, z])
                key = (
                    z["controls"]["corrected"] - z["controls"]["regressed"],
                    z["controls"]["controlErrorReduction"],
                    -strength,
                )
                if z["passed"] and (best is None or key > best[0]):
                    best = key, w, strength, amount, reg
    if best:
        _, w, strength, amount, reg = best
        q = grade("test", w, strength)
        report.update(
            selected=[amount, reg, strength],
            independent=q,
            eligibleForNativeComparison=q["passed"],
        )
        if q["passed"]:
            ck = out / "checkpoint"
            ck.mkdir(exist_ok=True)
            ref = ck / "maneuver-head.safetensors"
            shutil.copy2(reference / ref.name, ref)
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
                    "parent": hashlib.sha256(ref.read_bytes()).hexdigest(),
                },
            )
            model = ManeuverAdapter(ck)
            count = 0
            for sub in rows.values():
                for split in ("validation", "test"):
                    for r in sub[split]:
                        np.testing.assert_allclose(
                            model.predict(r["names"], *r["raw"]),
                            predict(r, w, strength),
                            rtol=1e-6,
                            atol=1e-8,
                        )
                        count += 1
            report["verifiedAfterReload"] = count
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "out", "physical", "media", "anchor", "west", "reference"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--whole-route", action="store_true")
    parser.add_argument("--loops", nargs=2, type=Path, action="append", default=[])
    run(**vars(parser.parse_args()))
