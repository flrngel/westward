"""Audit a complete, unassisted D1 commute against the fixed local 30-minute objective."""

import argparse
import hashlib
import json
from pathlib import Path

from compare_commute import audit, receipt
from decision_dataset import dump

BASELINE_SECONDS = 204887 / 60
MAX_SECONDS = 1800
MIN_METERS = 14300


def check(movie, checkpoint):
    run = receipt(movie)
    digest = hashlib.sha256()
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with shard.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    required = dict(seed=61583, routeIndex=2, trafficDensity="moderate", controlHz=5,
                    instrumentHz=60, policyRevision=digest.hexdigest())
    if any(run[key] != value for key, value in required.items()):
        raise ValueError("Unexpected traffic, route, control frequency or checkpoint")
    result = {}
    origin = None
    for row in audit(movie, run, None, result):
        step, state = row["decisionInterval"], row["operator"]
        if origin is None:
            origin = dict(camera=row["inputSHA256"], instruments=row["samples"][0])
        if step["authority"] == "guard" and list(row["modelInput"]["feasiblePaths"]) != ["yield"]:
            raise ValueError("Nonmandatory guard intervention")
        if any(state["actualCommand"][k] != v for k,v in row["command"].items()):
            raise ValueError(f"Controls not applied at {state['frame']}")
        if state["disabled"] and state["frame"] != run["final"]["frame"]:
            raise ValueError("Disabled vehicle resumed")
    final = result["final"]
    seconds = run["final"]["frame"] / 60
    if abs(seconds - run["final"]["simSeconds"]) > 1e-4:
        raise ValueError("Clock differs from physics ticks")
    checks = dict(nike=bool(final["atGoal"] and not run["final"]["disabled"]),
                  distance=final["odometerM"] >= MIN_METERS, time=seconds <= MAX_SECONDS,
                  model=final["modelCalls"] > 0, onRoad=result["offRoadSeconds"] == 0,
                  **{name: final[name] == 0 for name in ("collisions","contacts","peopleHit","redCrossings")})
    return dict(passed=all(checks.values()), checks=checks, settings=required, version=run["simulatorVersion"],
                origin=origin, baselineSeconds=BASELINE_SECONDS, maxSeconds=MAX_SECONDS, minMeters=MIN_METERS,
                timeReductionPercent=round(100*(1-seconds/BASELINE_SECONDS),2) if checks["nike"] else None,
                **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("movie", "checkpoint", "report"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    report = check(args.movie, args.checkpoint)
    dump(args.report, report)
    print(json.dumps(dict(passed=report["passed"], final=report["final"])))
    if not report["passed"]:
        raise SystemExit(1)
