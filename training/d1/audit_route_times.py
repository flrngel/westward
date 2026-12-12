"""Retrospective trip diagnosis. Never feed these scored clocks to a driver or trainer."""

import argparse
import json
from pathlib import Path


def read(path):
    receipt = json.loads(path.read_text())
    run = receipt.get("settings", {})
    keys = ("model", "onRoad", "collisions", "contacts", "peopleHit", "redCrossings")
    if run.get("seed") != 61583 or not all(receipt["checks"][k] for k in keys):
        return
    movie = path.parent / "full/drive"
    meta = json.loads(movie.with_suffix(".result.json").read_text())
    if (
        not meta["episodeComplete"]
        or meta.get("paused")
        or meta.get("branchedFrom")
        or meta.get("initialAlternative")
        or meta.get("routeStartM")
        or meta["startFrame"]
        or meta["trafficDensity"] != "moderate"
        or meta["routeIndex"] != 2
        or meta["seed"] != 61583
        or meta["instrumentHz"] != 60
        or meta["controlHz"] != 5
        or meta["policyRevision"] != run["policyRevision"]
    ):
        raise ValueError(path)
    previous = slow = 0
    times = [(0, 0)]
    origin = None
    decoder = json.JSONDecoder()
    with movie.with_suffix(".jsonl").open("rb") as f:
        for line in f:
            # The instrumented run already passed the full safety audit. Decode
            # only the operator field, not multi-megabyte geometry evidence.
            _, sep, tail = line.rpartition(b'"operator": ')
            if not sep:
                raise ValueError("Operator field missing")
            s = decoder.raw_decode(tail.decode())[0]
            frame = s["frame"]
            if (
                not 0 < frame - previous <= 12
                or s["trafficSeed"] != 61583
                or s["trafficDensity"] != "moderate"
            ):
                raise ValueError(path)
            if not previous:
                origin = s["remainingM"] + s["odometerM"]
            if s["disabled"] or s["motion"] != "road" or s["collisions"] or s["contacts"]["contacts"]:
                return
            slow += (frame - previous) * (abs(s["speedMph"]) < 1)
            if len(times) <= 28 and origin - s["remainingM"] >= len(times) * 500:
                times.append((frame, slow))
            if s["atGoal"]:
                if len(times) != 29 or frame != meta["final"]["frame"]:
                    raise ValueError("Unverified destination")
                times.append((frame, slow))
            previous = frame
    if previous != meta["final"]["frame"] or abs(receipt["final"]["seconds"] - previous / 60) > 0.001:
        raise ValueError(path)
    return origin, times


def survey(root, out):
    runs = {}
    origins = []
    for path in sorted(root.glob("round*/gate.json")):
        result = read(path)
        if result is not None:
            origin, times = result
            runs[path.parent.name] = times
            origins.append(origin)
    if not runs or max(origins) - min(origins) > 0.1:
        raise ValueError("Different route origins")
    end = 29
    completed = {k: ts[-1][0] for k, ts in runs.items() if len(ts) == end + 1}
    best = min(completed, key=completed.get)
    tables = {}
    for size in (1, 2, 4):
        sections = []
        for i in range(0, end, size):
            j = min(i + size, end)
            rows = {k: (v[j][0] - v[i][0], v[j][1] - v[i][1]) for k, v in runs.items() if len(v) > j}
            fastest = min(rows, key=rows.get)
            sections.append(
                {
                    "start": i * 500,
                    "finish": j * 500 if j < end else "entrance",
                    "samples": len(rows),
                    "fastest": fastest,
                    "ticks": rows[fastest][0],
                    "slowTicks": rows[fastest][1],
                    "incumbentTicks": rows[best][0],
                    "incumbentSlowTicks": rows[best][1],
                }
            )
        tables[size * 500] = {"seconds": sum(v["ticks"] for v in sections) / 60, "sections": sections}
    report = {
        "warning": "Cross-run section minima are neither a drive nor a physical lower bound.",
        "runs": len(runs),
        "best": best,
        "completed": {k: v / 60 for k, v in completed.items()},
        "tables": tables,
    }
    out.write_text(json.dumps(report, indent=2))
    print(len(runs), best, {k: q["seconds"] for k, q in tables.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    survey(**vars(p.parse_args()))
