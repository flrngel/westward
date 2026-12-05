"""Collect fresh closed-loop traffic beyond a failed continuous commute."""

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from corpus import traffic_targets
from evaluation_cases import cases
from episodes import build


def receipt(directory):
    return json.loads((directory / "drive.result.json").read_text())


def complete_seed(root, seed, split):
    directory = root / str(seed)
    primary = receipt(directory)
    if primary["seed"] != seed or primary.get("routeStartM", 0) or not primary.get("episodeComplete"):
        raise ValueError("A completed attempt from Burnside Bridge is required")
    with (directory / "drive.jsonl").open() as stream:
        first = json.loads(next(stream))["operator"]
    length = first["remainingM"] + first["odometerM"]
    route_km = Counter()
    exposures = Counter()
    encounters = Counter()
    segments = []
    furthest = 0
    while True:
        run = receipt(directory)
        actual_start = run.get("routeStartM", 0)
        if (run["seed"] != seed or run["policyRevision"] != primary["policyRevision"]
                or run["trafficDensity"] != primary["trafficDensity"] or run["routeIndex"] != primary["routeIndex"]
                or run["simulatorVersion"] != primary["simulatorVersion"] or run.get("branchedFrom")
                or run.get("initialAlternative") or run["paused"] or not run.get("episodeComplete")):
            raise ValueError(f"Unexpected recording identity in {directory}")
        final = run["final"]
        end = length if final["atGoal"] else length - final["remainingM"]
        if not (directory / "episodes").exists():
            build(directory / "drive.jsonl", directory / "episodes")
        episode = directory / "episodes"
        manifest = json.loads((episode / "manifest.json").read_text())
        if manifest["seed"] != seed or manifest.get("routeStartM", 0) != actual_start:
            raise ValueError("Incorrect episode metadata")
        targets = traffic_targets(directory / "drive.jsonl", episode, run["controlTicks"])
        route_km.update(manifest["controlsPerEstimatedRouteKm"])
        exposures.update(manifest["counts"])
        encounters.update(manifest["scenarioEncounters"])
        segments.append(dict(
            directory=str(directory.relative_to(root)), startM=actual_start, endM=round(end, 2),
            resumedRecording=False, unobservedGapBeforeM=round(max(0, actual_start - furthest), 2),
            terminal=manifest["terminal"], counts=manifest["counts"], scenarios=manifest["scenarioEncounters"],
            evaluatorTraffic=targets, evaluatorCases=cases(episode, final["frame"]), sourceSHA256=manifest["sourceSHA256"], cameraSHA256=manifest["sourceCameraSHA256"],
        ))
        previous_end = furthest
        furthest = max(furthest, end)
        result = dict(
            seed=seed, split=split, routeLengthM=round(length, 2), continuousArrival=primary["final"]["atGoal"],
            entranceReachedInASection=any(s["terminal"]["atGoal"] for s in segments[1:]),
            controlsPerEstimatedRouteKm=dict(sorted(route_km.items(), key=lambda item: int(item[0]))),
            counts=exposures, scenarioEncounters=encounters,
            unobservedGapM=round(sum(row["unobservedGapBeforeM"] for row in segments), 2),
            segments=segments,
        )
        report = root / str(seed) / "sections.json"
        tmp = report.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        os.replace(tmp, report)
        if final["atGoal"]:
            break
        # Re-enter upstream of the failure. If that overlap fails to add 100 m,
        # start the next independent scene beyond the obstruction and record the gap.
        start = max(0, int(furthest) - 35)
        if furthest - previous_end < 100 or start <= actual_start:
            start = int(max(furthest, actual_start)) + 75
        if start >= length - 35:
            break
        directory = root / str(seed) / "sections" / f"from-{start:05d}m"
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / "drive.result.json").exists():
            print(f"Collecting seed {seed} from route metre {start}", flush=True)
            with (directory / "record.log").open("a") as log:
                subprocess.run(
                    ["node", "scripts/nike-commute/record.mjs", str(directory / "drive.mp4"),
                     "--seed", str(seed), "--route-start-m", str(start)],
                    stdout=log, stderr=subprocess.STDOUT, check=True,
                    env=dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1"),
                )
    return result


def publish_index(root):
    corpus = json.loads((root / "corpus.json").read_text())
    groups = {"train": [], "validation": [], "test": []}
    reports = []
    for entry in corpus["runs"]:
        seed, split = entry["seed"], entry["split"]
        path = root / str(seed) / "sections.json"
        if not path.exists():
            return
        report = json.loads(path.read_text())
        if report["seed"] != seed or report["split"] != split:
            raise ValueError("Seed split does not match the primary corpus")
        for part in report["segments"]:
            groups[split].append(dict(seed=seed, episode=part["directory"] + "/episodes", startM=part["startM"],
                                      continuousDeparture=part["startM"] == 0))
        reports.append(report)
    counts, encounters = Counter(), Counter()
    for report in reports:
        counts.update(report["counts"])
        encounters.update(report["scenarioEncounters"])
    seeds = sorted(r["seed"] for r in reports)
    folds = [dict(trainSeeds=[other for other in seeds if other != seed], evaluationSeeds=[seed]) for seed in seeds]
    index = dict(schema="westward.route-coverage.v1", policy=corpus["policy"], revision=corpus["policyRevision"],
                 reviewedManeuverTargets=0, counts=counts, scenarioEncounters=encounters, splits=groups, leaveOneSeedOut=folds, runs=reports)
    target = root / "route-coverage.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(index, indent=2) + "\n")
    os.replace(tmp, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    args = parser.parse_args()
    complete_seed(args.root.resolve(), args.seed, args.split)
    publish_index(args.root.resolve())
