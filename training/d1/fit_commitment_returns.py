"""Fit D1 on camera-in-the-loop returns, using detached trials as auxiliary training data."""

import argparse
import json
from collections import Counter
from pathlib import Path

from drivers.local_vision.maneuver_head import ManeuverAdapter
from extract_fresh_choices import extract
from fit_commute_preferences import cohort
from fit_short_preference import anchor_sets, fit, grade, prepare, save


def mix(rows, budget):
    """Give each traffic seed an equal share of this source's training budget."""
    if not rows:
        raise ValueError("Empty source")
    totals = Counter()
    for _, _, _, target, loc in rows:
        totals[loc[0]] += target["weight"]
    return [
        (
            h,
            v,
            p,
            dict(y, weight=budget * y["weight"] / (len(totals) * totals[loc[0]])),
            loc,
        )
        for h, v, p, y, loc in rows
    ]


def assess(base, model, name, current, archive, anchor):
    sources = {"cameraLoop": current[name]}
    for kind in ("exploration", "model"):
        sources[kind] = [r for r in archive[name] if cohort(r[-1][0]) == kind]
    if not all(sources.values()):
        raise ValueError("Missing evaluated source")
    return {k: grade(base, model, rr) for k, rr in sources.items()} | {
        "anchorLoss": grade(base, model, anchor[name])["referenceLosses"]
    }


def rank(before, after):
    if after["anchorLoss"]:
        return None
    gains = {}
    for k in ("cameraLoop", "model", "exploration"):
        a, b = before[k], after[k]
        if any(b[n] > a[n] for n in ("incidentRelease", "unsafeRelease")):
            return None
        gains[k] = b["clippedContinuationMeters"] - a["clippedContinuationMeters"]
    if min(gains[k] for k in ("model", "exploration")) < -1:
        return None
    if (
        gains["cameraLoop"] < 0.55
        or after["cameraLoop"]["correct"] < before["cameraLoop"]["correct"]
    ):
        return None
    return gains["cameraLoop"], sum(gains.values()), after["cameraLoop"]["correct"]


def run(current, archive, anchors, reference, out):
    sets = [
        {row[-1][0] for source in (archive, current) for row in source[k]}
        for k in ("train", "validation", "test")
    ]
    if any(
        61583 in s or any(s & other for other in sets[i + 1 :])
        for i, s in enumerate(sets)
    ):
        raise ValueError("Seed leakage")
    base = ManeuverAdapter(reference)
    fresh, detached, ap = [
        prepare(x["train"], base) for x in (current, archive, anchors)
    ]
    out.mkdir(parents=True, exist_ok=True)
    result = dict(
        passed=False,
        seeds=list(map(sorted, sets)),
        eligible={k: len(v) for k, v in current.items()},
        candidates=[],
    )
    if len(fresh) < 8 or any(len(current[k]) < 3 for k in ("test", "validation")):
        result["reason"] = "Insufficient independent camera-loop returns"
    else:
        score = lambda model, name: assess(base, model, name, current, archive, anchors)
        before = score(base, "validation")
        result["referenceValidation"] = before
        best = None
        for primary in (0.28, 0.60):
            budget = len(detached)
            train = mix(fresh, primary * budget) + mix(detached, (1 - primary) * budget)
            model = fit(train, ap, 382, 1.5, 2.0)
            for strength in (0.3, 0.65, 1.0):
                path = (
                    out
                    / "fit"
                    / f"event-{round(primary * 100)}-{round(strength * 100)}"
                )
                save(path, reference, model, strength)
                after = score(ManeuverAdapter(path), "validation")
                result["candidates"].append(dict(name=path.name, validation=after))
                key = rank(before, after)
                if key is not None and (best is None or key > best[0]):
                    best = key, path
        if best:
            path = best[1]
            before, after = [score(m, "test") for m in (base, ManeuverAdapter(path))]
            result.update(
                selected=path.name,
                referenceIndependent=before,
                independent=after,
                passed=rank(before, after) is not None,
            )
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "corpus",
        "targets",
        "aux_corpus",
        "aux_targets",
        "anchor",
        "westward",
        "reference",
        "out",
    ):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    report = run(
        extract(a.corpus, a.targets),
        extract(a.aux_corpus, a.aux_targets),
        anchor_sets(a.anchor, a.westward),
        a.reference,
        a.out,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "candidates"}))
