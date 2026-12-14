"""Compare measured three-second continuations of two actions from the same recorded decision."""

import argparse
import json
from pathlib import Path


def read(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def trial(dataset, frame):
    event = next((r for r in read(dataset / "events.jsonl") if r["startFrame"] == frame), None)
    if event is None or event["authority"] not in ("model", "experiment"):
        raise ValueError("Select a decision frame with multiple feasible actions")
    if event["observedManeuver"] not in event["feasible"]:
        raise ValueError("Infeasible recorded maneuver")
    result = next(
        r
        for r in read(dataset / "outcomes.jsonl")
        if r["sequence"] == event["sequence"] and r["window"] == "next_3s"
    )
    if not result["complete"]:
        raise ValueError("Three seconds of observed continuation required")
    return event, result


def compare(first, second, frame):
    a, x = trial(first, frame)
    b, y = trial(second, frame)
    if a["caseSHA256"] != b["caseSHA256"] or x["endFrame"] != y["endFrame"]:
        raise ValueError("Different sensor state, control history, policy, scenario or outcome horizon")
    if a["observedManeuver"] == b["observedManeuver"]:
        raise ValueError("The rollouts must execute different initial maneuvers")
    return dict(
        schema="westward.paired-decision.v1",
        startFrame=frame,
        caseSHA256=a["caseSHA256"],
        feasible=a["feasible"],
        trials=[
            dict(
                action=e["observedManeuver"],
                authority=e["authority"],
                sourceSHA256=json.loads((p / "manifest.json").read_text())["sourceSHA256"],
                outcome=o,
            )
            for p, e, o in ((first, a, x), (second, b, y))
        ],
        firstMinusSecondRouteProgressM=y["remainingMAtEnd"] - x["remainingMAtEnd"],
        label=None,
        labelStatus="needs_independent_review",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--frame", type=int, required=True)
    args = p.parse_args()
    print(json.dumps(compare(args.first, args.second, args.frame), indent=2))
