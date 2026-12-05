"""Collect independent native D1 camera windows in unsampled approach bins."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from corpus import traffic_targets
from episodes import build
from evaluation_cases import cases
from spatial_density import density, write


def capture(root, url):
    coverage = json.loads((root / "route-coverage.json").read_text())
    corpus = json.loads((root / "corpus.json").read_text())
    geography = json.loads((root / "geography.json").read_text())
    seeds = {r["seed"]: r for r in coverage["runs"]}
    supplemental = []
    summaries = []
    repo = Path(__file__).resolve().parents[2]
    for reference in geography["runs"]:
        data = json.loads((root / reference["index"]).read_text())
        seed = data["seed"]
        report = seeds[seed]
        length = report["routeLengthM"]
        for bucket in data["bins"]:
            # The episode terminates within 10 m of the entrance. Never spawn at the gate.
            if bucket["exposures"] or length - bucket["startM"] <= 10:
                continue
            station = int((bucket["startM"] + bucket["endM"]) / 2)
            relative = Path(str(seed)) / "spatial-probes" / f"from-{station:05d}m"
            directory = root / relative
            directory.mkdir(parents=True, exist_ok=True)
            log = directory / "drive.jsonl"
            result = log.with_suffix(".result.json")
            if not result.exists():
                print(f"Collecting seed {seed} camera window at route metre {station}", flush=True)
                with (directory / "record.log").open("a") as output:
                    subprocess.run([sys.executable, str(repo / "scripts/nike-commute/record-model.py"),
                                    str(directory / "drive.mp4"), "--url", url, "--seed", str(seed),
                                    "--route-start-m", str(station), "--seconds", "8"],
                                   cwd=repo, stdout=output, stderr=subprocess.STDOUT, check=True,
                                   env=dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1"))
            receipt = json.loads(result.read_text())
            if (receipt["seed"] != seed or receipt["routeStartM"] != station or receipt["paused"]
                    or receipt["policyRevision"] != coverage["revision"] or receipt["startFrame"] != 0
                    or receipt["trafficDensity"] != corpus["trafficDensity"] or receipt["routeIndex"] != corpus["routeIndex"]
                    or receipt["simulatorVersion"] != corpus["simulatorVersion"]
                    or receipt["branchedFrom"] or receipt["initialAlternative"]):
                raise ValueError(f"Invalid independent probe {directory}")
            ep = directory / "episodes"
            if not ep.exists():
                build(log, ep)
            manifest = json.loads((ep / "manifest.json").read_text())
            traffic = traffic_targets(log, ep, receipt["controlTicks"])
            part = dict(seed=seed, split=data["split"], directory=str(relative), startM=station,
                        selection="previously_empty_25m_bin", terminal=manifest["terminal"], counts=manifest["counts"],
                        scenarios=manifest["scenarioEncounters"], sourceSHA256=manifest["sourceSHA256"],
                        cameraSHA256=manifest["sourceCameraSHA256"], evaluatorTraffic=traffic,
                        evaluatorCases=cases(ep, receipt["final"]["frame"]))
            sampled = density(root, dict(report, segments=[part]))
            for original, extra in zip(data["bins"], sampled["bins"], strict=True):
                if extra["exposures"]:
                    for field in ("exposures", "moving", "modelCalls"):
                        original[field] += extra[field]
                    original["windows"].extend(extra["windows"])
            if not bucket["exposures"]:
                raise ValueError(f"Probe missed its selected bin at {station}")
            supplemental.append(part)
        target = Path(str(seed)) / "geography-with-probes.json"
        bins = data["bins"]
        data.update(observedBins=sum(bool(b["exposures"]) for b in bins), movingBins=sum(bool(b["moving"]) for b in bins),
                    movingExposures=sum(b["moving"] for b in bins),
                    belowOneMphExposures=sum(b["exposures"] - b["moving"] for b in bins),
                    minimumExposuresPerObservedBin=min(b["exposures"] for b in bins if b["exposures"]))
        write(root / target, data)
        summaries.append(dict(index=str(target), **{k: v for k, v in data.items() if k != "bins"},
                              unobservedBins=[b["startM"] for b in bins if not b["exposures"]]))
    counts = Counter()
    for part in supplemental:
        counts.update(part["counts"])
    splits = {split: list(episodes) for split, episodes in coverage["splits"].items()}
    for part in supplemental:
        splits[part["split"]].append(dict(seed=part["seed"], episode=part["directory"] + "/episodes",
             startM=part["startM"], continuousDeparture=False, selection=part["selection"]))
    write(root / "spatial-probes.json", dict(schema="westward.independent-spatial-probes.v1", counts=counts,
          reviewedManeuverTargets=0, runs=summaries, probes=supplemental, allEpisodeSplits=splits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--url", required=True, help="Local simulator Vite URL")
    args = parser.parse_args()
    capture(args.root.resolve(), args.url)
