"""Export causal D1 decision intervals and evaluator-only outcomes from a temporal recording."""

import argparse
import collections
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from .scenarios import ScenarioIndex
    from .build import digest, read_rows, view
else:
    from scenarios import ScenarioIndex
    from build import digest, read_rows, view


def emit(file, row):
    file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def outcome(start, previous):
    return dict(
        startFrame=start,
        endFrame=start,
        controls=0,
        slowSeconds=0.0,
        redCrossings=0,
        collisions=0 if previous is not None or start == 0 else None,
        contacts=0 if previous is not None or start == 0 else None,
        peopleHit=0 if previous is not None or start == 0 else None,
        offRoadSeconds=0.0,
        distanceM=0.0 if previous is not None or start == 0 else None,
        routeProgressM=0.0 if previous is not None else None,
    )


def advance(totals, start, state, previous, inputs):
    dt = (state["frame"] - start) / 60
    totals["endFrame"] = state["frame"]
    totals["remainingMAtEnd"] = state["remainingM"]
    totals["disabled"] = state["disabled"]
    for field, value in (
        ("minimumObservedGapM", inputs["temporal"]["frontGapM"]),
        ("minimumObservedTtcS", inputs["temporal"]["timeToContactS"]),
    ):
        if value is not None and value >= 0:
            totals[field] = min(totals.get(field, value), value)
    accel = abs(inputs["vehicle"]["longitudinalAccelMps2"])
    totals["peakAbsAccelerationMps2"] = max(accel, totals.get("peakAbsAccelerationMps2", 0))
    totals["controls"] += 1
    totals["slowSeconds"] += dt if abs(state["speedMph"]) < 1 else 0
    totals["offRoadSeconds"] += dt if state["motion"] != "road" else 0
    totals["redCrossings"] += sum(s["aspect"] == "red" for s in state.get("signalCrossings", []))
    if totals["contacts"] is not None:
        for k in ("contacts", "peopleHit"):
            totals[k] += state["contacts"][k] - (previous["contacts"][k] if previous else 0)
        totals["collisions"] += state["collisions"] - (previous["collisions"] if previous else 0)
        totals["distanceM"] += state["odometerM"] - (previous["odometerM"] if previous else 0)
    if totals["routeProgressM"] is not None:
        totals["routeProgressM"] += previous["remainingM"] - state["remainingM"]


def write_episode(log, out, run):
    counts = collections.Counter()
    pending = collections.deque()
    source = log.with_suffix(".inputs.zip")
    (out / "images").mkdir()
    active = previous = None
    expected = run["startFrame"]
    command_prefix = hashlib.sha256()
    if expected:
        # A deterministic branch must identify all commands up to its starting frame.
        parent = log.parent / run["branchedFrom"] if run.get("branchedFrom") else None
        if parent is None or not parent.with_suffix(".jsonl").exists():
            raise ValueError("Missing branch prefix for paired-state verification")
        for past in read_rows(parent.with_suffix(".jsonl")):
            if past["observationFrame"] >= expected:
                break
            command_prefix.update(
                json.dumps([past["observationFrame"], past["command"]], sort_keys=True).encode()
            )
            previous = past["operator"]
        if previous is None or previous["frame"] != expected or previous.get("trafficSeed", 8421) != run["seed"]:
            raise ValueError("Missing pre-branch state for measured outcome deltas")
    recording_hash = digest(log)
    with ExitStack() as stack:
        files = {
            n: stack.enter_context((out / f"{n}.jsonl").open("w"))
            for n in ("events", "observations", "controls", "outcomes", "scenarios")
        }
        archive = stack.enter_context(zipfile.ZipFile(source))
        scenarios = ScenarioIndex(lambda window: emit(files["scenarios"], window), expected, run["final"]["frame"])
        coverage = collections.Counter()
        red_crossings = 0

        def finish_horizon(case, complete):
            seq, totals = case
            emit(files["outcomes"], dict(sequence=seq, window="next_3s", complete=complete, **totals))

        for row in read_rows(log):
            step = row.get("decisionInterval")
            if not step:
                raise ValueError(
                    "Temporal recorder receipts required; old per-frame decisions are not intervals"
                )
            start = row["observationFrame"]
            op = row["operator"]
            seq = step["sequence"]
            if op.get("trafficSeed", 8421) != run["seed"]:
                raise ValueError(f"Inconsistent traffic seed at {start}")
            if start != expected or op["frame"] <= start:
                raise ValueError(f"Noncontiguous recording at {start}")
            if any(op["actualCommand"][k] != v for k, v in row["command"].items()):
                raise ValueError(f"Unacknowledged controls at {start}")
            expected = op["frame"]
            if bool(row["answers"]) != step["modelCalled"]:
                raise ValueError("A continued intent or a guard cannot supply a model response")
            jpeg = archive.read(f"{start:07}.jpg")
            if hashlib.sha256(jpeg).hexdigest() != row["inputSHA256"]:
                raise ValueError(f"Camera receipt mismatch at {start}")
            inputs = row["modelInput"]
            scenarios.observe(inputs, step, start, op["frame"])
            station = row["observation"]["routeEstimate"]["stationM"]
            coverage[max(0, int((station + run.get("routeStartM", 0)) // 1000))] += 1
            red_crossings += sum(s["aspect"] == "red" for s in op.get("signalCrossings", []))
            if step["newInterval"]:
                if active is not None:
                    if seq != active[0] + 1:
                        raise ValueError("Noncontiguous decision sequences")
                    emit(files["outcomes"], dict(sequence=active[0], window="intent", **active[1]))
                active = (seq, outcome(start, previous))
                pending.append((seq, outcome(start, previous)))
                event = dict(
                    sequence=seq,
                    startFrame=start,
                    trigger=step["trigger"],
                    authority=step["authority"],
                    observedManeuver=step["maneuver"],
                    state=inputs,
                    query=row["modelQuery"],
                    feasible=list(inputs["feasiblePaths"]),
                    modelViewSHA256=row["modelViewSHA256"],
                    label=None,
                    labelStatus="needs_independent_outcome" if step["modelCalled"] else "forced",
                )
                key = [
                    run["seed"],
                    *([run["routeStartM"]] if run.get("routeStartM") else []),
                    run["routeIndex"],
                    run["trafficDensity"],
                    run["simulatorVersion"],
                    run["policyRevision"],
                    start,
                    command_prefix.hexdigest(),
                    inputs,
                    row["modelQuery"],
                    row["modelViewSHA256"],
                ]
                event["caseSHA256"] = hashlib.sha256(
                    json.dumps(key, separators=(",", ":")).encode()
                ).hexdigest()
                if step["modelCalled"]:
                    png = view(row, jpeg)
                    name = f"images/{start:07}.png"
                    (out / name).write_bytes(png)
                    event.update(image=name, modelResponse=row["answers"])
                emit(files["events"], event)
                counts["events"] += 1
                counts["modelCalls"] += int(step["modelCalled"])
            if active is None or seq != active[0]:
                raise ValueError("An interval has no starting event; supply the joined recording")
            emit(
                files["observations"],
                dict(
                    sequence=seq,
                    frame=start,
                    timeS=step["observedAtS"],
                    cameraEntry=f"{start:07}.jpg",
                    cameraSHA256=row["inputSHA256"],
                    instruments=row["samples"],
                    vehicle=inputs["vehicle"],
                    navigation=inputs["navigation"],
                    temporal=inputs["temporal"],
                    road=inputs["road"],
                    nearbyRoadUsers=inputs["nearbyRoadUsers"],
                    feasible=inputs["feasiblePaths"],
                ),
            )
            emit(files["controls"], dict(sequence=seq, startFrame=start, endFrame=op["frame"],
                                         selected=step["maneuver"], applied=op["actualCommand"]))
            advance(active[1], start, op, previous, inputs)
            for _, totals in pending:
                advance(totals, start, op, previous, inputs)
            while pending and op["frame"] - pending[0][1]["startFrame"] >= 180:
                finish_horizon(pending.popleft(), True)
            counts["controlTicks"] += 1
            counts["instrumentSamples"] += len(row["samples"])
            command_prefix.update(json.dumps([start, row["command"]], sort_keys=True).encode())
            previous = op
        if active is None or expected != run["final"]["frame"]:
            raise ValueError("Missing or incomplete control receipts")
        emit(files["outcomes"], dict(sequence=active[0], window="intent", **active[1]))
        for case in pending:
            finish_horizon(case, False)
        scenarios.finish()
    try:
        os.link(source, out / "cameras.zip")
    except OSError:
        shutil.copyfile(source, out / "cameras.zip")
    manifest = dict(
        schema="westward.decision-episodes.v1",
        seed=run["seed"],
        route=run["routeIndex"],
        routeStartM=run.get("routeStartM", 0),
        density=run["trafficDensity"],
        sourceSHA256=recording_hash,
        sourceCameraArchive="cameras.zip",
        sourceCameraSHA256=digest(source),
        counts=counts,
        scenarioEncounters=scenarios.counts,
        controlsPerEstimatedRouteKm=dict(sorted(coverage.items())),
        terminal=dict(atGoal=run["final"]["atGoal"], reason=run["reason"], remainingM=run["final"]["remainingM"],
                      odometerM=run["final"]["odometerM"], contacts=run["final"]["contacts"],
                      collisions=run["final"]["collisions"], redCrossings=red_crossings),
        reviewedManeuverTargets=0,
        splitGroup=dict(route=run["routeIndex"], seed=run["seed"], density=run["trafficDensity"]),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build(log, out):
    run = json.loads(log.with_suffix(".result.json").read_text())
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "episode"
        stage.mkdir()
        manifest = write_episode(log, stage, run)
        os.rename(stage, out)
    print(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.log, args.out)
