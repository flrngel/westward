"""Compare synchronized recorder receipts to the historical drive and a candidate."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path


def lines(path):
    with path.with_suffix(".jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            applied = row["operator"]["actualCommand"]
            if any(applied[k] != v for k, v in row["command"].items()):
                raise ValueError(f"Unacknowledged command at frame {row['observationFrame']}")
            yield row


def compare(base, candidate, history):
    results = [json.loads(p.with_suffix(".result.json").read_text()) for p in (base, candidate)]
    for key in ("seed", "routeIndex", "trafficDensity", "decisionHz", "startFrame"):
        if results[0][key] != results[1][key]:
            raise ValueError(f"Runs differ in {key}")
    fields = ("modelViewSHA256", "modelInput", "modelQuery", "answers", "command")
    original = lines(history)
    parity = dict.fromkeys(fields, 0)
    applied = same_choice = count = base_rows = candidate_rows = 0
    first_change = None
    for a, b in zip_longest(lines(base), lines(candidate)):
        if a:
            baseline = next(original)
            if a["observationFrame"] != baseline["observationFrame"]:
                raise ValueError("Historical baseline frames do not align")
            base_rows += 1
            for key in parity:
                parity[key] += a[key] == baseline[key]
        if b:
            candidate_rows += 1
        if not a or not b:
            continue
        if a["observationFrame"] != b["observationFrame"]:
            raise ValueError("Candidate frames do not align")
        if count == 0 and a["modelViewSHA256"] != b["modelViewSHA256"]:
            raise ValueError("Different initial sensor observations")
        count += 1
        if a["command"] == b["command"]:
            applied += 1
        elif first_change is None:
            first_change = a["observationFrame"]
        same_choice += a["roadScene"]["selected"] == b["roadScene"]["selected"]
    if not count:
        raise ValueError("No paired observations")
    original.close()
    report = dict(
        seed=results[0]["seed"],
        route=results[0]["routeIndex"],
        traffic=results[0]["trafficDensity"],
        baseRows=base_rows,
        candidateRows=candidate_rows,
        pairedRows=count,
        historicalBaseMatches=parity,
        identicalAppliedCommands=applied,
        identicalSelectedPaths=same_choice,
        firstDifferentCommandFrame=first_change,
    )
    for key, r in zip(("base", "candidate"), results, strict=True):
        state = r["final"]
        report[key] = dict(
            model=r["policy"],
            revision=r["policyRevision"],
            reason=r["reason"],
            seconds=round(state["simSeconds"], 3),
            odometerM=state["odometerM"],
            remainingM=state["remainingM"],
            collisions=state["collisions"],
            contacts=state["contacts"]["contacts"],
            peopleHit=state["contacts"]["peopleHit"],
            atGoal=state["atGoal"],
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate", "history"):
        p.add_argument(name, type=Path, help="A recorder output with an adjacent JSONL receipt")
    args = p.parse_args()
    print(json.dumps(compare(args.base, args.candidate, args.history), indent=2))
