"""Audit a direct D1 departure or compare two recordings over their common driving time."""

import argparse
import collections
import hashlib
import json
import subprocess
from itertools import zip_longest
from pathlib import Path
from zipfile import ZipFile

from compare import lines


def sha(data):
    return hashlib.sha256(data).hexdigest()


def receipt(path):
    run = json.loads(path.with_suffix(".result.json").read_text())
    if (not run["episodeComplete"] or run["startFrame"] or run.get("routeStartM", 0)
            or run.get("branchedFrom") or run.get("initialAlternative") or run["paused"]):
        raise ValueError(f"Expected a completed origin departure with no intervention at {path}")
    return run


def snapshot(state, slow, calls, reds):
    return dict(seconds=round(state["simSeconds"], 3), odometerM=round(state["odometerM"], 3),
                remainingM=round(state["remainingM"], 3), belowOneMphSeconds=round(slow, 3),
                modelCalls=calls, collisions=state["collisions"], contacts=state["contacts"]["contacts"],
                peopleHit=state["contacts"]["peopleHit"], redCrossings=reds, street=state["street"],
                atGoal=state["atGoal"])


def audit(path, run, horizon, report, *, direct_window=False):
    frame = calls = reds = offroad = ticks = slow = 0
    reasons = collections.Counter()
    actions = collections.Counter()
    held = None
    last = None
    peak = 0.0
    with ZipFile(path.with_suffix(".inputs.zip")) as archive:
        for row in lines(path):
            state = row["operator"]
            step = row["decisionInterval"]
            action = step["maneuver"]
            # The simulator stops on the physics tick that enters the goal,
            # which can be earlier than the next 5 Hz control boundary.
            elapsed = state["frame"] - frame
            terminal = state["frame"] == run["final"]["frame"] and (state["atGoal"] or state["disabled"])
            if (row["observationFrame"] != frame or not (elapsed == 12 or terminal and 0 < elapsed < 12)
                    or state["trafficSeed"] != run["seed"] or row["revision"] != run["policyRevision"]
                    or state["trafficDensity"] != run["trafficDensity"]
                    or state.get("routeStartM", 0) != run.get("routeStartM", 0)):
                raise ValueError(f"Drive continuity or configuration mismatch at {frame}")
            if sha(archive.read(f"{frame:07}.jpg")) != row["inputSHA256"]:
                raise ValueError(f"Unverified sensor exposure at {frame}")
            if step["authority"] not in ("model", "guard") or step["modelCalled"] != bool(row["answers"]):
                raise ValueError(f"Invalid action authority at {frame}")
            if step["modelCalled"]:
                held = row["answers"]["maneuver"]["choice"]
                calls += 1
                actions[held] += 1
            elif step["authority"] == "guard":
                held = "yield"
            if held != action or action != row["roadScene"]["selected"] or action not in row["modelInput"]["feasiblePaths"]:
                raise ValueError(f"Unexplained maneuver at {frame}")
            frame = state["frame"]
            ticks += 1
            slow += elapsed * (abs(state["speedMph"]) < 1)
            peak = max(peak, abs(state["speedMph"]))
            offroad += elapsed * (state["motion"] != "road")
            reds += sum(s["aspect"] == "red" for s in state.get("signalCrossings", []))
            if frame > run["final"]["frame"] - 5400:
                reasons[(step["authority"], action, row["modelInput"]["road"]["constraint"])] += 1
            if frame == horizon:
                report["commonTime"] = snapshot(state, slow/60, calls, reds)
            last = state
            yield row
        if (not frame or ticks != run["controlTicks"] or calls != run["modelCalls"]
                or last != run["final"] or len(archive.namelist()) != run["controlTicks"]):
            raise ValueError(f"Recorder totals differ at {path}")
    if last["atGoal"] != (run["reason"] == "Nike entrance reached"):
        raise ValueError(f"Inconsistent arrival receipt at {path}")
    video = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,nb_frames,duration", "-of", "json", str(path)
    ]))["streams"][0]
    if abs(float(video["duration"]) - 2 - last["simSeconds"] / run["playbackSpeed"]) > 0.11:
        raise ValueError(f"Movie length differs from the trip at {path}")
    report.update(policy=run["policy"], revision=run["policyRevision"], reason=run["reason"],
                  final=snapshot(last, slow/60, calls, reds), peakMph=round(peak, 2), offRoadSeconds=round(offroad/60, 3),
                  controlTicks=run["controlTicks"], segmentCount=1 if direct_window else run["segments"], calledManeuvers=dict(actions),
                  last90sMostFrequent=[dict(authority=a, maneuver=m, constraint=c, ticks=n)
                                       for (a, m, c), n in reasons.most_common(4)],
                  memoryPeakBytes=None if direct_window else run["peakWorkerFootprintBytes"], video=video,
                  resultSHA256=sha(path.with_suffix(".result.json").read_bytes()))


def compare(base, candidate=None):
    runs = [receipt(base)]
    keys = ("seed", "routeIndex", "trafficDensity", "simulatorVersion", "controlHz", "instrumentHz",
            "detectorRevision", "roadSurfaceRevision", "episodeLimitSeconds")
    settings = {k: runs[0][k] for k in keys}
    if candidate is None:
        result = dict(settings=settings, drive={})
        for _ in audit(base, runs[0], None, result["drive"]):
            pass
        return result
    runs.append(receipt(candidate))
    if any(runs[0][k] != runs[1][k] for k in keys):
        raise ValueError("The two simulator configurations differ")
    horizon = min(r["final"]["frame"] for r in runs) // 12 * 12
    result = dict(settings=settings, base={}, candidate={}, firstChange=None)
    left, right = audit(base, runs[0], horizon, result["base"]), audit(candidate, runs[1], horizon, result["candidate"])
    verified = 0
    for a, b in zip_longest(left, right):
        if not a or not b or result["firstChange"]:
            continue
        for field in ("inputSHA256", "modelViewSHA256", "modelInput", "modelQuery", "samples"):
            if a[field] != b[field]:
                raise ValueError(f"Different {field} before any action change at {a['observationFrame']}")
        verified += 1
        if a["command"] != b["command"] or a["decisionInterval"]["maneuver"] != b["decisionInterval"]["maneuver"]:
            result["firstChange"] = dict(frame=a["observationFrame"], seconds=a["observationFrame"]/60,
                                         street=a["modelInput"]["navigation"]["street"],
                                         inputSHA256=a["inputSHA256"], modelViewSHA256=a["modelViewSHA256"],
                                         base=a["answers"], candidate=b["answers"])
    result["verifiedPrefixExposures"] = verified
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    args = parser.parse_args()
    print(json.dumps(compare(args.base, args.candidate), indent=2, allow_nan=False))
