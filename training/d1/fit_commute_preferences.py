"""Fit short D1 decisions with separate checks on exploratory and model-driven traffic."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from extract_fresh_choices import extract
from fit_short_preference import anchor_sets, fit, grade, prepare, save

from drivers.local_vision.maneuver_head import ManeuverAdapter

ARCHIVED = {8421, 17389, 29443}
SAFETY = {"incident", "continuation incident", "clearance"}


def cohort(seed):
    return "model" if seed in ARCHIVED else "exploration"


def weighted(prepared, duration):
    counts = Counter(r[-1][0] for r in prepared)
    mean = len(prepared) / len(counts)
    rows = []
    for h, v, lp, y, loc in prepared:
        gain = y.get("continuedGainM")
        # A safety loss carries no positive reward, even if the attempted action
        # made progress. Neighbouring frames and seeds share a training budget.
        if y["reason"] in SAFETY:
            utility = 2.4
        elif duration and gain is not None:
            utility = min(2.6, 0.45 + abs(gain) / 5)
        else:
            utility = 1.0
        w = y["weight"] * utility * np.sqrt(mean / counts[loc[0]])
        rows.append((h, v, lp, dict(y, weight=w), loc))
    return rows


def evaluate(base, candidate, rows, anchors):
    groups = {
        k: [r for r in rows if cohort(r[-1][0]) == k] for k in ("model", "exploration")
    }
    if not all(groups.values()):
        raise ValueError("Both independently collected driving cohorts are required")
    return {k: grade(base, candidate, rr) for k, rr in groups.items()} | {
        "anchorLosses": grade(base, candidate, anchors)["referenceLosses"]
    }


def improvement(reference, scores):
    if scores["anchorLosses"]:
        return None
    gain = []
    correct = 0
    for k in ("model", "exploration"):
        a, b = reference[k], scores[k]
        if any(b[key] > a[key] for key in ("unsafeRelease", "incidentRelease")):
            return None
        extra = b["clippedContinuationMeters"] - a["clippedContinuationMeters"]
        if extra < -1 or b["correct"] < a["correct"] - 1:
            return None
        gain.append(extra)
        correct += b["correct"] - a["correct"]
    if sum(gain) < 2 or correct < 1:
        return None
    return min(gain), sum(gain), correct


def run(sets, anchors, reference, out):
    out.mkdir(exist_ok=True, parents=True)
    base = ManeuverAdapter(reference)
    seeds = [{r[-1][0] for r in sets[k]} for k in ("train", "validation", "test")]
    if any(61583 in s for s in seeds) or any(
        s & t for i, s in enumerate(seeds) for t in seeds[i + 1 :]
    ):
        raise ValueError("Traffic seed leakage")
    prep, ap = (prepare(rr, base) for rr in (sets["train"], anchors["train"]))
    vrows, vref = sets["validation"], anchors["validation"]
    val = evaluate(base, base, vrows, vref)
    best = None
    history = []
    for with_duration in (False, True):
        train = weighted(prep, with_duration)
        for hold in (1.2, 2.8):
            model = fit(train, ap, 373, 1.2, hold)
            for mix in (0.24, 0.48, 0.78, 1.0):
                path = (
                    out
                    / "fit"
                    / f"road-{int(with_duration)}-{round(hold * 10)}-{round(mix * 100)}"
                )
                save(path, reference, model, mix)
                scores = evaluate(base, ManeuverAdapter(path), vrows, vref)
                rank = improvement(val, scores)
                history.append({"candidate": path.name, "scores": scores})
                if rank is not None and (best is None or rank > best[0]):
                    best = rank, path
    res = {
        "training": len(prep),
        "anchors": len(ap),
        "seeds": [sorted(s) for s in seeds],
        "referenceValidation": val,
        "candidates": history,
        "passed": False,
    }
    if best:
        candidate = ManeuverAdapter(best[1])
        rr, aa = sets["test"], anchors["test"]
        before, after = (evaluate(base, m, rr, aa) for m in (base, candidate))
        res.update(
            selected=best[1].name,
            referenceIndependent=before,
            independent=after,
            passed=improvement(before, after) is not None,
        )
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "dataset", "reference", "anchors", "westward", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    r = run(
        extract(a.corpus, a.dataset),
        anchor_sets(a.anchors, a.westward),
        a.reference,
        a.output,
    )
    print(json.dumps({k: v for k, v in r.items() if k != "candidates"}))
