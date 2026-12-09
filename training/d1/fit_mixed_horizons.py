"""Learn safe progress from camera decisions measured under two physical commitment lengths."""

import hashlib
import json
import sys
from pathlib import Path

from drivers.local_vision.maneuver_head import ManeuverAdapter
from fit_brake_advance import canon, candidate, extract, score
from fit_paired_anchors import arguments, changes, train


def source(corpus, folder):
    labels = {
        (r["seed"], r["section"], r["frame"])
        for r in json.loads((folder / "paired-labels.json").read_text())
    }
    groups = extract(corpus, folder)
    indexed = {}
    for seed, group in groups.items():
        rows = [
            canon(json.loads(line))
            for line in (folder / f"inputs-{seed}.jsonl").read_text().splitlines()
        ]
        rows = [r for r in rows if (seed, r["section"], r["frame"]) in labels]
        indexed[seed] = {}
        for r, item in zip(rows, group, strict=True):
            key = r["section"], r["frame"]
            signature = hashlib.sha256(
                json.dumps(
                    [r["pixels"], r["query"], r["state"], r["menu"]],
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            if key in indexed[seed]:
                raise ValueError("Repeated source frame")
            indexed[seed][key] = signature, item
    return indexed


def combine(short, long):
    result = {}
    for key in sorted(short.keys() | long.keys()):
        a = short.get(key)
        b = long.get(key)
        if a and b and a[0] != b[0]:
            raise ValueError("The same exposure has different driver inputs")
        # A physical failure at either duration is relevant. Equivalent observations contribute once.
        chosen = a if a and a[1][4] == "yield" else (b or a)
        result[key] = chosen[1]
    return result


def report(head, short, long):
    return {
        k: score(head, list(v.values()))
        for k, v in (("short", short), ("challenging", long))
    }


def run(args):
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(args.westward))
    from choice import features, records

    short, long = [source(args.corpus, f) for f in (args.paired, args.longer)]
    combined = {seed: combine(short[seed], long[seed]) for seed in short}
    short_sets = {seed: {k: combined[seed][k] for k in short[seed]} for seed in short}
    long_sets = {seed: {k: combined[seed][k] for k in long[seed]} for seed in short}
    anchor = {
        s: [
            (*r[:4], t["label"], 0.0, "reference")
            for r, t in zip(
                features(args.anchors / s),
                records(args.anchors / s / "targets.jsonl"),
                strict=True,
            )
        ]
        for s in ("train", "validation", "test")
    }
    ref = ManeuverAdapter(args.reference)

    def grade(head, seed):
        return report(head, short_sets[seed], long_sets[seed])

    before = grade(ref, 17389)
    history = []
    best = None
    for weight in (2.0, 6.0):
        added = train(list(combined[8421].values()), anchor["train"], ref, weight)
        for mix in (0.20, 0.40, 0.65, 0.85, 1.0):
            path = out / "fit" / f"joint-{int(weight)}-{round(100 * mix)}"
            candidate(ref, added, mix, path)
            head = ManeuverAdapter(path)
            v = grade(head, 17389)
            lost = changes(ref, head, anchor["validation"])
            history.append(dict(model=path.name, scores=v, referenceLosses=lost))
            a, b = v["short"], v["challenging"]
            prev, hard = before["short"], before["challenging"]
            if (
                lost
                or a["unsafeRelease"] > prev["unsafeRelease"]
                or b["unsafeRelease"] > hard["unsafeRelease"]
            ):
                continue
            if a["correct"] < prev["correct"] - 1 or b["correct"] < hard["correct"] + 3:
                continue
            rank = (
                b["correct"] + a["correct"],
                -b["unsafeRelease"],
                a["correct"],
                -mix,
                -weight,
            )
            if best is None or rank > best[0]:
                best = rank, path
    outcome = dict(
        rows={k: len(v) for k, v in combined.items()},
        referenceValidation=before,
        candidates=history,
        passed=False,
    )
    if best:
        h = ManeuverAdapter(best[1])
        test, prev = grade(h, 29443), grade(ref, 29443)
        lost = changes(ref, h, anchor["test"])
        passed = (
            not lost
            and all(test[k]["unsafeRelease"] <= prev[k]["unsafeRelease"] for k in test)
            and test["short"]["correct"] >= prev["short"]["correct"] - 1
            and test["challenging"]["correct"] > prev["challenging"]["correct"]
        )
        outcome.update(
            selected=best[1].name,
            independent=test,
            referenceIndependent=prev,
            referenceLosses=lost,
            passed=passed,
        )
    (out / "results.json").write_text(json.dumps(outcome, indent=2) + "\n")
    print({k: v for k, v in outcome.items() if k != "candidates"})


if __name__ == "__main__":
    run(arguments())
