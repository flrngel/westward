"""Build a seed-separated corpus from continuous, closed-loop Nike attempts."""

import argparse
import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from episodes import build, digest
from evaluation_cases import cases


def traffic_targets(log, directory, ticks):
    # Replay in a separate process. Simulator labels never enter the model input exporter.
    output = directory / "evaluator-traffic.jsonl"
    current = False
    if output.exists():
        with output.open() as source:
            first = source.readline()
        current = bool(first and json.loads(first).get("schema") == "westward.evaluator-traffic.v2")
    if not current:
        script = Path(__file__).resolve().parents[2] / "scripts/nike-commute/reconstruction-reference.mjs"
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            staged = Path(tmp) / output.name
            with staged.open("w") as dest:
                fast = subprocess.run(["node", str(script), str(log), "--traffic-targets"], stdout=dest, capture_output=False,
                                      stderr=subprocess.PIPE, text=True)
                if fast.returncode:
                    if "replay" not in fast.stderr.lower():
                        raise RuntimeError(fast.stderr)
                    dest.seek(0)
                    dest.truncate()
                    subprocess.run(["node", str(script.with_name("browser-traffic.mjs")), str(log)], stdout=dest, check=True)
            os.replace(staged, output)
    counts = Counter(dict.fromkeys(("exposures", "withActors", "withOnRouteSignal", "withOnRouteStopControl",
                                    "withFallenPerson", "npcContactEvents", "egoContactEvents"), 0))
    for line in read_targets(output):
        if line["frame"] != counts["exposures"] * 12:
            raise ValueError(f"Missing evaluator exposure at {line['frame']}")
        counts["exposures"] += 1
        counts["withActors"] += bool(line["actors"])
        counts["withOnRouteSignal"] += any(s["onRoute"] for s in line["signals"])
        counts["withOnRouteStopControl"] += any(s["onRoute"] for s in line["stopControls"])
        counts["withFallenPerson"] += bool(line["fallen"])
        for incident in line["incidentsAfterControl"]:
            if incident["type"] in ("vehicle_cyclist_contact", "vehicle_pedestrian_contact"):
                counts["egoContactEvents" if incident["vehicleId"] == "ego" else "npcContactEvents"] += 1
    if counts["exposures"] != ticks:
        raise ValueError("Evaluator and camera coverage differ")
    return counts


def read_targets(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def assemble(root, splits):
    runs = []
    totals, encounters = Counter(), Counter()
    identity = None
    used = set()
    for split, seeds in splits.items():
        for seed in seeds:
            if seed in used:
                raise ValueError(f"Traffic seed {seed} occurs more than once")
            used.add(seed)
            directory = root / str(seed)
            log = directory / "drive.jsonl"
            receipt = json.loads(log.with_suffix(".result.json").read_text())
            if (receipt["seed"] != seed or receipt.get("paused") or receipt.get("startFrame") != 0
                    or receipt.get("branchedFrom") or receipt.get("initialAlternative") or receipt.get("routeStartM", 0)
                    or receipt["reason"] == "Evaluation window complete" or not receipt.get("episodeComplete")):
                raise ValueError(f"A continuous terminal recording is required for seed {seed}")
            setup = {k: receipt[k] for k in ("policy", "policyRevision", "routeIndex", "simulatorVersion", "trafficDensity")}
            if identity is not None and identity != setup:
                raise ValueError("Use the same model, route, simulator and traffic preset for all seeds")
            identity = setup
            episode = directory / "episodes"
            if episode.exists():
                cached = json.loads((episode / "manifest.json").read_text())
                if cached["sourceSHA256"] != digest(log) or cached["sourceCameraSHA256"] != digest(log.with_suffix(".inputs.zip")):
                    raise ValueError(f"Cached episode hashes differ from the source for seed {seed}")
            else:
                build(log, episode)
            manifest = json.loads((episode / "manifest.json").read_text())
            if (manifest["seed"] != seed or manifest["counts"]["controlTicks"] != receipt["controlTicks"]
                    or manifest["counts"]["modelCalls"] != receipt["modelCalls"]
                    or manifest["terminal"]["reason"] != receipt["reason"]
                    or not (episode / "scenarios.jsonl").is_file()):
                raise ValueError(f"Episode and recording disagree for seed {seed}")
            targets = traffic_targets(log, episode, receipt["controlTicks"])
            with log.open() as f:
                first = json.loads(next(f))
            for name in ("counts", "scenarioEncounters"):
                (totals if name == "counts" else encounters).update(manifest[name])
            runs.append(dict(
                seed=seed, split=split, episode=str(episode.relative_to(root)),
                firstCameraSHA256=first["inputSHA256"], sourceSHA256=manifest["sourceSHA256"],
                sourceCameraSHA256=manifest["sourceCameraSHA256"], counts=manifest["counts"],
                evaluatorTraffic=targets, evaluatorCases=cases(episode, receipt["final"]["frame"]), scenarios=manifest["scenarioEncounters"], routeKm=manifest["controlsPerEstimatedRouteKm"],
                outcome=manifest["terminal"], simSeconds=receipt["final"]["simSeconds"],
                peakRecorderTreeBytes=receipt.get("peakWorkerFootprintBytes"),
            ))
    if len(used) < 2:
        raise ValueError("Supply at least two distinct traffic seeds")
    result = dict(schema="westward.traffic-seed-corpus.v1", **identity, runs=runs,
                  counts=totals, scenarioEncounters=encounters, arrivals=sum(r["outcome"]["atGoal"] for r in runs),
                  reviewedManeuverTargets=0)
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as tmp:
        json.dump(result, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, root / "corpus.json")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for split in ("train", "validation", "test"):
        p.add_argument("--" + split, type=int, nargs="*", default=[])
    args = p.parse_args()
    result = assemble(args.root, {s: getattr(args, s) for s in ("train", "validation", "test")})
    print(json.dumps({"arrivals": result["arrivals"], "counts": result["counts"]}))
