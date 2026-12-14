"""Train the native D1 choice slot on distinguishable physical pedal outcomes."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pacing_examples
import duration_choices
import wait_returns
import fit_action_values as v
import numpy as np
from demonstrated_lanes import coverage
from demonstration_seeds import splits as traffic_splits
from fit_seed_consensus import predict, review_stopped_maneuvers
from safetensors.numpy import load_file, save_file

from drivers.local_vision.action_values import (
    CONSENSUS_SCHEMA,
    CONTROL_SCHEMA,
    FORECAST_SCHEMA,
    trajectory_features,
    traffic_pacing,
    through_traffic,
    reference_wait,
    green_queue_wait,
    reference_slow,
    FILE,
    control_features,
    features,
)
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.wheel_forecast import WheelForecast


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


def measured_controls(corpus, dataset, whole_route, supplement=None):
    """Join camera schedules on their verified teacher tape without repeating physical moments."""
    build(corpus, dataset, whole_route)
    primary = v.demonstrations.extract(corpus, dataset)
    if supplement is None:
        return primary, None
    if not whole_route:
        raise ValueError("Supplementary windows require the complete primary route")
    extra = dataset.parent / "regular-dataset"
    build(supplement, extra)
    other = v.demonstrations.extract(supplement, extra)
    receipt = {}
    for split, seeds in traffic_splits().items():
        for seed in seeds:
            a, b = [
                json.loads((r / f"camera-{seed}" / "summary.json").read_text())
                for r in (corpus, supplement)
            ]
            ticks = b["stats"]["ticks"]
            blocks, tail = divmod(ticks, 450)
            if (
                a["sourceTapeSHA256"] != b["sourceTapeSHA256"]
                or not b["cameraEvidenceSHA256"]
                or b["sampling"] != "chronological-onboard-v1"
                or ticks != 3000
                or b["stats"]["photos"] != 125 * blocks + min(tail, 125)
            ):
                raise ValueError(
                    "Regular camera windows differ from the registered teacher"
                )
        key = lambda r: (r[-1][0], r[-1][2])
        seen = {key(r) for r in primary[split]}
        additions = [r for r in other[split] if key(r) not in seen]
        receipt[split] = {
            "fullRoute": len(primary[split]),
            "newRegular": len(additions),
            "sameFrameDiscarded": len(other[split]) - len(additions),
            "teacherHashes": {
                str(seed): json.loads(
                    (corpus / f"camera-{seed}" / "summary.json").read_text()
                )["sourceTapeSHA256"]
                for seed in traffic_splits(True)[split]
            },
        }
        primary[split].extend(additions)
        if len({key(r) for r in primary[split]}) != len(primary[split]):
            raise ValueError("Repeated teacher traffic moment")
    return primary, receipt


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
                result.append(
                    (xx[i] - xx[j], d, 0.97, w * r.get("trainingWeight", 1.0), loc[0])
                )
    by = Counter()
    for *_, w, k in result:
        by[k] += w
    return [(x, p, y, w / (len(by) * by[k])) for x, p, y, w, k in result]


def gains(rr, w, strength, predictor=predict):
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
        b = n[np.argmax(predictor(r, w, strength))]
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
    corpus,
    out,
    physical,
    media,
    anchor,
    west,
    reference,
    loops,
    whole_route=False,
    supplement=None,
    control_history=False,
    wheel_forecast=None,
    preserve_hazards=False,
    traffic_only=False,
    test_physical_progress=False,
    duration_corpus=None,
    pacing_corpus=None,
    wait_corpus=None,
    wait_only=False,
    include_slow=False,
    through_only=False,
    transfer_wait=False,
    green_queue=False,
    diagnostic_export=False,
):
    out.mkdir(exist_ok=True, parents=True)
    if through_only and not (traffic_only and preserve_hazards and not wait_only):
        raise ValueError(
            "A through-lane residual requires the general protected traffic scope"
        )
    if green_queue and (not wait_only or include_slow):
        raise ValueError(
            "A green-queue decision requires a native wait and fresh governing signal"
        )
    if include_slow and not wait_only:
        raise ValueError("Expanded pacing requires the reference wait scope")
    if transfer_wait and not wait_only:
        raise ValueError("Wait transfer requires the reference wait scope")
    if wait_only and not (traffic_only and preserve_hazards):
        raise ValueError(
            "Reference-wait fitting requires the traffic scope and hazard constraints"
        )
    dataset = out / "dataset"
    controls, sources = measured_controls(corpus, dataset, whole_route, supplement)
    base = ManeuverAdapter(reference)
    sets = {
        "controls": controls,
        "physical": v.extract(media, physical),
        "anchors": v.anchors(anchor, west),
    }
    for i, (c, d) in enumerate(loops):
        sets[f"loop{i}"] = v.extract(c, d)
    if pacing_corpus and not duration_corpus:
        raise ValueError(
            "Supplemental transitions require the original duration controls"
        )
    pacing_coverage = None
    if duration_corpus:
        if not whole_route or not supplement:
            raise ValueError("Duration training requires the verified combined corpus")
        extra_dataset = out / "duration-dataset"
        duration_choices.build(duration_corpus, extra_dataset, corpus)
        sets["duration"] = v.demonstrations.extract(duration_corpus, extra_dataset)
        if pacing_corpus:
            path = out / "pacing-dataset"
            pacing_coverage = pacing_examples.build(
                pacing_corpus, path, corpus, extra_dataset
            )
            additions = v.demonstrations.extract(pacing_corpus, path)
            sets["duration"] = {
                sp: [*rr, *additions[sp]] for sp, rr in sets["duration"].items()
            }
    if wait_corpus:
        if not (wait_only and wheel_forecast):
            raise ValueError(
                "Measured wait returns require the native wait scope and a verified wheel forecast"
            )
        extra_dataset = out / "wait-dataset"
        report_wait = wait_returns.build(wait_corpus, extra_dataset)
        if min(report_wait["signedExposures"].values()) == 0:
            raise ValueError("Insufficient signed wait outcomes on independent traffic")
        sets["wait"] = v.demonstrations.extract(wait_corpus / "media", extra_dataset)
    lookup = None
    forecast_weights = {}
    forecast_digest = None
    if wheel_forecast:
        if not (whole_route and supplement and control_history):
            raise ValueError(
                "The forecast recipe uses both verified camera schedules and onboard motion history"
            )
        index = wheel_forecast / "report.json"
        forecast_digest = hashlib.sha256(index.read_bytes()).hexdigest()
        card = json.loads(index.read_text())
        registered = set(traffic_splits(True)["train"])
        if (
            not card["passed"]
            or registered != set(card["trainingSeeds"])
            or set(card["folds"]) != {"all", *map(str, registered)}
        ):
            raise ValueError("Missing traffic-independent wheel forecast")
        for s, h in card["seedHashes"].items():
            if (
                json.loads((corpus / f"camera-{s}" / "summary.json").read_text())[
                    "sourceTapeSHA256"
                ]
                != h
            ):
                raise ValueError(
                    "Forecast source differs from the verified camera corpus"
                )
        folds = {}
        for k, h in card["folds"].items():
            path = wheel_forecast / f"{k}.safetensors"
            if hashlib.sha256(path.read_bytes()).hexdigest() != h:
                raise ValueError("Forecast weights changed")
            weights = load_file(path)
            folds[k] = WheelForecast(weights)
            if k == "all":
                forecast_weights = weights

        def lookup(split, loc, state):
            # A hyperparameter chosen on validation never exposes the held-out traffic to training.
            # A training row from a teacher seed always uses trees fitted without that seed.
            f = (
                folds[str(loc[0])]
                if split == "train" and loc[0] in registered
                else folds["all"]
            )
            return trajectory_features(f.travel(state))

    rows, rep = v.transform(
        sets,
        base,
        control_features if control_history else features,
        per_observation=lookup,
    )
    domains = {
        k: z for k, z in rows.items() if k not in ("controls", "duration", "wait")
    }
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

    def applicable(r):
        return (
            green_queue_wait
            if green_queue
            else reference_slow
            if include_slow
            else reference_wait
        )(r["names"], r["p"], r["raw"][1])

    def fit(group, amount, reg):
        def selected(k):
            train = [
                r
                for r in rows[k]["train"]
                if k == "anchors" or r["loc"][0] not in group
            ]
            if through_only:
                train = [r for r in train if through_traffic(r["raw"][1])]
            if not wait_only:
                return train
            if not transfer_wait:
                return [r for r in train if applicable(r)]
            weighted = []
            for r in train:
                # Keep the original scope at inference. Only the training loss
                # borrows other measured decisions, in proportion to D1's uncertainty.
                p = r["p"]
                mass = p[r["names"].index("yield")] / max(1e-9, max(p))
                weight = 1.0 if applicable(r) else 0.12 + 0.35 * mass
                weighted.append({**r, "trainingWeight": weight})
            return weighted

        dm = {k: v.comparisons(selected(k), k == "anchors") for k in domains}
        dm["demo"] = pairs(selected("controls"))
        if duration_corpus:
            # Give the short pedal evidence and longer motion evidence equal budgets.
            dp = duration_choices.pairs(selected("duration"))
            if not dp:
                raise ValueError("Empty recorded duration labels in a training fold")
            dm["demo"] = [(x, p, y, 0.5 * w) for x, p, y, w in [*dm["demo"], *dp]]
        hazards = [row for k in domains if k != "anchors" for row in selected(k)]
        constraint = v.hazard_differences(hazards) if preserve_hazards else []
        if wait_corpus:
            measured = selected("wait")
            ww = wait_returns.comparisons(measured)
            if ww:
                dm["demo"] = [(x, p, y, w * 0.5) for x, p, y, w in [*dm["demo"], *ww]]
            constraint.extend(wait_returns.hazards(measured))
        return v.solve(dm, amount, reg, constraint)

    def deployed(r, w, strength):
        return (
            r["p"]
            if (traffic_only and not traffic_pacing(r["raw"][1]))
            or (wait_only and not applicable(r))
            or (through_only and not through_traffic(r["raw"][1]))
            else predict(r, w, strength)
        )

    def grade(split, w, strength):
        ctl = gains(rows["controls"][split], w, strength, deployed)
        z = v.measure(domains, split, w, strength, predictor=deployed)
        audit = review_stopped_maneuvers(rows["anchors"][split], w, strength, deployed)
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
        temporal = None
        if duration_corpus:
            temporal = duration_choices.grade(
                rows["duration"][split], w, strength, deployed
            )
            success = (
                safe
                and ctl["corrected"] >= ctl["regressed"]
                and ctl["controlErrorReduction"] >= 0
                and temporal["corrected"] > temporal["regressed"]
                and temporal["trajectoryErrorReductionM"] >= 0
            )
        wait = None
        if wait_corpus:
            wait = wait_returns.grade(rows["wait"][split], w, strength, deployed)
            safe = safe and not wait["newDanger"]
            success = (
                safe
                and not ctl["regressed"]
                and ctl["controlErrorReduction"] >= 0
                and wait["corrected"] > wait["regressed"]
                and wait["savedS"] > 0
            )
        return {
            "wait": wait,
            "duration": temporal,
            "controls": ctl,
            "domains": z,
            "retentionReview": audit,
            "safe": safe,
            "passed": success,
        }

    report = {
        "eligibleForNativeComparison": False,
        "controls": {k: len(a) for k, a in rows["controls"].items()},
        "sampling": sources,
        "physicalWaitCoverage": report_wait if wait_corpus else None,
        "durationCounts": {k: len(a) for k, a in rows["duration"].items()}
        if duration_corpus
        else None,
        "controlHistory": control_history,
        "additionalPacingCoverage": pacing_coverage,
        "trafficPacingOnly": traffic_only,
        "throughTrafficOnly": through_only,
        "referenceWaitOnly": wait_only and not include_slow,
        "referenceSlowOrWait": include_slow,
        "transferWaitEvidence": transfer_wait,
        "observedGreenQueueOnly": green_queue,
        "referenceWaitCounts": {
            k: sum(applicable(r) for r in sub["train"]) for k, sub in rows.items()
        }
        if wait_only
        else None,
        "constrainedTrainingHazards": len(
            v.hazard_differences(
                [row for k in domains if k != "anchors" for row in rows[k]["train"]]
            )
        )
        if preserve_hazards
        else None,
        "wheelForecastSHA256": forecast_digest,
        "omittedSeeds": [seeds[i::5] for i in range(5)],
        "validation": [],
    }

    def physical_screen(result):
        m = result["domains"]["model"]
        y = result["controls"]
        return (
            result["safe"]
            and (
                not result["duration"]
                or result["duration"]["corrected"] >= result["duration"]["regressed"]
            )
            and not result["retentionReview"]
            and not y["regressed"]
            and y["controlErrorReduction"] >= 0
            and m["correctDelta"] > 0
            and m["meters"] > 4.66
            and m["changes"] >= 2
        )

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
                if duration_corpus:
                    d = z["duration"]
                    key = (
                        d["corrected"] - d["regressed"],
                        d["trajectoryErrorReductionM"],
                        *key,
                    )
                if wait_only:
                    # Fit for physically measured releases. Every preservation and safety
                    # counter is also checked on a separate set before deployment.
                    key = (z["domains"]["model"]["meters"], *key)
                if wait_corpus:
                    t = z["wait"]
                    key = (t["corrected"] - t["regressed"], t["savedS"], *key)
                if (
                    z["passed"]
                    or (wait_only and not wait_corpus and physical_screen(z))
                ) and (best is None or key > best[0]):
                    best = key, w, strength, amount, reg
    if best:
        _, w, strength, amount, reg = best
        q = grade("test", w, strength)
        report.update(
            selected=[amount, reg, strength],
            independent=q,
            eligibleForNativeComparison=q["passed"],
        )
        # A held-out pedal tie is inconclusive about travel time. Authorize a new
        # native experiment only if both disjoint traffic cohorts already improve
        # measured model-origin continuations without losing safety or imitation.
        frozen_validation = next(
            x[3] for x in report["validation"] if x[:3] == report["selected"]
        )

        report["eligibleForFreshPhysicalTest"] = bool(
            test_physical_progress
            and not wait_corpus
            and all(physical_screen(a) for a in (q, frozen_validation))
        )
        # A diagnostic checkpoint is explicitly unpromoted. Its actual closed-loop
        # controls can be investigated on a new seed without counting it as a pass.
        report["diagnosticOnly"] = bool(
            diagnostic_export
            and not wait_corpus
            and not q["passed"]
            and not report["eligibleForFreshPhysicalTest"]
            and wait_only
            and all(
                z["safe"] and not z["retentionReview"] for z in (q, frozen_validation)
            )
        )
        if (
            q["passed"]
            or report["eligibleForFreshPhysicalTest"]
            or report["diagnosticOnly"]
        ):
            ck = out / "checkpoint"
            ck.mkdir(exist_ok=True)
            ref = ck / "maneuver-head.safetensors"
            shutil.copy2(reference / ref.name, ref)
            save_file(
                {
                    k: np.ascontiguousarray(a)
                    for k, a in {
                        **rep,
                        **forecast_weights,
                        "weight": w,
                        "strength": np.array([strength]),
                    }.items()
                },
                ck / FILE,
                metadata={
                    "scope": "observed green queue"
                    if green_queue
                    else "reference slow"
                    if include_slow
                    else "reference wait"
                    if wait_only
                    else "through traffic"
                    if through_only
                    else "traffic pacing"
                    if traffic_only
                    else "all",
                    "schema": FORECAST_SCHEMA
                    if wheel_forecast
                    else CONTROL_SCHEMA
                    if control_history
                    else CONSENSUS_SCHEMA,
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
                            deployed(r, w, strength),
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
    parser.add_argument("--test-physical-progress", action="store_true")
    parser.add_argument("--duration-corpus", type=Path)
    parser.add_argument("--pacing-corpus", type=Path)
    parser.add_argument("--wait-corpus", type=Path)
    parser.add_argument("--diagnostic-export", action="store_true")
    parser.add_argument("--green-queue", action="store_true")
    parser.add_argument("--transfer-wait", action="store_true")
    parser.add_argument("--wait-only", action="store_true")
    parser.add_argument("--include-slow", action="store_true")
    parser.add_argument("--through-only", action="store_true")
    parser.add_argument("--traffic-only", action="store_true")
    parser.add_argument("--preserve-hazards", action="store_true")
    parser.add_argument("--wheel-forecast", type=Path)
    parser.add_argument("--control-history", action="store_true")
    parser.add_argument("--supplement", type=Path)
    parser.add_argument("--loops", nargs=2, type=Path, action="append", default=[])
    run(**vars(parser.parse_args()))
