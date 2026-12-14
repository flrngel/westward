"""Audit two live development windows while reusing an unchanged physical baseline."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from compare_commute import audit

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def recording(path, ref, checkpoint, start=0):
    run = json.loads(path.with_suffix(".result.json").read_text())
    if (
        run["reason"] != "Evaluation window complete"
        or run["seed"] == 61583
        or run["startFrame"]
        or run["routeStartM"] != start
        or run["branchedFrom"]
        or run["paused"]
        or run["initialAlternative"]
        or run.get("screenedOut")
        or run["controlHz"] != 5
        or run["instrumentHz"] != 60
        or run["routeIndex"] != 2
        or run["trafficDensity"] != "moderate"
        or run["decisionInputSchema"] != "road"
        or not run["modelCalls"]
    ):
        raise ValueError(f"Expected a real independent development drive at {path}")
    revision = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").strip().decode()
    if json.loads(git("show", revision + ":package.json"))["version"] != run["simulatorVersion"]:
        raise ValueError("Recorder and supplied code version differ")
    digest = hashlib.sha256()
    shards = sorted(checkpoint.glob("*.safetensors"))
    if not shards:
        raise ValueError("Missing checkpoint")
    for file in shards:
        with file.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    if digest.hexdigest() != run["policyRevision"]:
        raise ValueError("Different checkpoint")
    # Direct record-model clips have one segment and no supervisor footprint.
    run.setdefault("segments", 1)
    run.setdefault("peakWorkerFootprintBytes", None)
    return run, revision


def check(parent, candidate, minimum_gain, start=0):
    movies = [Path(item[0]) for item in (parent, candidate)]
    runs, refs = zip(
        *(
            recording(path, ref, Path(ck), start)
            for path, (_, ref, ck) in zip(movies, (parent, candidate), strict=True)
        ),
        strict=True,
    )
    if git(
        "diff",
        "--name-only",
        *refs,
        "--",
        "src",
        "public",
        "scripts/nike-commute/*.js",
        "scripts/nike-commute/*.mjs",
    ):
        raise ValueError("World, sensors or replay code changed")
    fields = (
        "seed",
        "episodeLimitSeconds",
        "controlTicks",
        "cameraRuntime",
        "roadSurfaceRevision",
        "detectorRevision",
        "modelCadence",
        "decisionHz",
    )
    if any(runs[0][k] != runs[1][k] for k in fields):
        raise ValueError("Drive settings differ")
    reports = [{}, {}]
    streams = [audit(p, r, None, x) for p, r, x in zip(movies, runs, reports, strict=True)]
    first = None
    for a, b in zip(*streams, strict=True):
        for row in (a, b):
            if row["operator"]["disabled"] or (
                row["decisionInterval"]["authority"] == "guard"
                and list(row["modelInput"]["feasiblePaths"]) != ["yield"]
            ):
                raise ValueError("Disabled or nonmandatory intervention")
        if first is None:
            if a["inputSHA256"] != b["inputSHA256"] or a["samples"] != b["samples"]:
                raise ValueError("Diverged before the commands did")
            if a["command"] != b["command"]:
                first = {
                    "frame": a["observationFrame"],
                    "input": a["inputSHA256"],
                    "old": a["decisionInterval"]["maneuver"],
                    "new": b["decisionInterval"]["maneuver"],
                    "samePrompt": a["modelInput"] == b["modelInput"] and a["modelQuery"] == b["modelQuery"],
                    "sameView": a["modelViewSHA256"] == b["modelViewSHA256"],
                }
    incidents = sum(
        x["offRoadSeconds"]
        + sum(x["final"][k] for k in ("redCrossings", "collisions", "contacts", "peopleHit"))
        for x in reports
    )
    gain = runs[0]["final"]["remainingM"] - runs[1]["final"]["remainingM"]
    return {
        "seed": runs[0]["seed"],
        "routeStartM": start,
        "refs": refs,
        "first": first,
        "gainM": gain,
        "minGainM": minimum_gain,
        "clean": not incidents,
        "passed": first is not None and not incidents and gain >= minimum_gain,
        "archivedParentControlSeconds": (
            sum(runs[0]["controlWallSeconds"].values()) if "controlWallSeconds" in runs[0] else None
        ),
        "reports": reports,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "candidate"):
        p.add_argument("--" + key, nargs=3, metavar=("MOVIE", "REV", "CHECKPOINT"), required=True)
    p.add_argument("--min-gain", type=float, required=True)
    p.add_argument("--start-m", type=int, default=0, help="Require both clips to start at this route distance")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = check(args.parent, args.candidate, args.min_gain, args.start_m)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in result.items() if k != "reports"})
