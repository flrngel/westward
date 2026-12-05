"""Index recorded camera exposures in equal physical stretches of the Nike route."""

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def density(root, report):
    length = report["routeLengthM"]
    width = 25
    bins = [
        dict(startM=start, endM=min(length, start + width), exposures=0, moving=0,
             modelCalls=0, windows=[])
        for start in range(0, math.ceil(length), width)
    ]
    for part in report["segments"]:
        directory = part["directory"]
        station = part["startM"]
        previous_bin = None
        exposures = calls = 0
        with (root / directory / "drive.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                # Sensor state is pre-control. The operator state on the same row is post-control.
                index = min(len(bins) - 1, max(0, math.floor(station / width)))
                bucket = bins[index]
                if index != previous_bin:
                    bucket["windows"].append(dict(episode=directory, startFrame=row["observationFrame"]))
                bucket["windows"][-1]["endFrame"] = row["operator"]["frame"]
                bucket["exposures"] += 1
                bucket["moving"] += abs(row["modelInput"]["vehicle"]["speedMph"]) >= 1
                called = row["decisionInterval"]["modelCalled"]
                bucket["modelCalls"] += called
                exposures += 1
                calls += called
                previous_bin = index
                station = length - row["operator"]["remainingM"]
        if (exposures, calls) != (part["counts"]["controlTicks"], part["counts"]["modelCalls"]):
            raise ValueError(f"Camera or model-call count mismatch in {directory}")
    observed = [b for b in bins if b["exposures"]]
    moving = sum(b["moving"] for b in bins)
    summary = dict(
        routeBins=len(bins), observedBins=len(observed), movingBins=sum(b["moving"] > 0 for b in bins),
        movingExposures=moving, belowOneMphExposures=sum(b["exposures"] for b in bins) - moving,
        minimumExposuresPerObservedBin=min(b["exposures"] for b in observed),
    )
    return dict(seed=report["seed"], split=report["split"], binWidthM=width, **summary, bins=bins)


def index(root):
    coverage = json.loads((root / "route-coverage.json").read_text())
    groups = Counter()
    reports = []
    for run in coverage["runs"]:
        data = density(root, run)
        target = Path(str(run["seed"])) / "geography-25m.json"
        write(root / target, data)
        groups.update(i for i, bucket in enumerate(data["bins"]) if bucket["exposures"])
        reports.append(dict(index=str(target), **{key: value for key, value in data.items() if key != "bins"}))
    result = dict(schema="westward.physical-route-density.v1", binWidthM=25, routeBins=reports[0]["routeBins"],
                  binsWithAnySeed=len(groups), binsWithEverySeed=sum(n == len(reports) for n in groups.values()),
                  runs=reports)
    write(root / "geography.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    index(parser.parse_args().root)
