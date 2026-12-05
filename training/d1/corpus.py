"""Build a seed-separated corpus from continuous, closed-loop Nike attempts."""

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from episodes import build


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
                    or receipt.get("branchedFrom") or receipt.get("initialAlternative")
                    or receipt["reason"] == "Evaluation window complete" or not receipt.get("episodeComplete")):
                raise ValueError(f"A continuous terminal recording is required for seed {seed}")
            setup = {k: receipt[k] for k in ("policy", "policyRevision", "routeIndex", "simulatorVersion", "trafficDensity")}
            if identity is not None and identity != setup:
                raise ValueError("Use the same model, route, simulator and traffic preset for all seeds")
            identity = setup
            episode = directory / "episodes"
            if not episode.exists():
                build(log, episode)
            manifest = json.loads((episode / "manifest.json").read_text())
            if (manifest["seed"] != seed or manifest["counts"]["controlTicks"] != receipt["controlTicks"]
                    or manifest["counts"]["modelCalls"] != receipt["modelCalls"]
                    or manifest["terminal"]["reason"] != receipt["reason"]
                    or not (episode / "scenarios.jsonl").is_file()):
                raise ValueError(f"Episode and recording disagree for seed {seed}")
            with log.open() as f:
                first = json.loads(next(f))
            for name in ("counts", "scenarioEncounters"):
                (totals if name == "counts" else encounters).update(manifest[name])
            runs.append(dict(
                seed=seed, split=split, episode=str(episode.relative_to(root)),
                firstCameraSHA256=first["inputSHA256"], sourceSHA256=manifest["sourceSHA256"],
                sourceCameraSHA256=manifest["sourceCameraSHA256"], counts=manifest["counts"],
                scenarios=manifest["scenarioEncounters"], routeKm=manifest["controlsPerEstimatedRouteKm"],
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
