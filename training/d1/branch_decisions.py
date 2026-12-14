"""Compare one feasible intervention with native D1 under identical camera and traffic conditions."""

import argparse
import base64
import copy
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
from playwright.sync_api import sync_playwright

from build import read_rows, view
from decision_dataset import dump, traffic
from episodes import advance, outcome

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/nike-commute"))
from drive_history import branch_from, initial_exposure
from drivers.local_vision.direct_policy import SensorPolicy, REVISION, queue_hold
from drivers.local_vision.memory_pressure import require_headroom, footprint, FOOTPRINT_LIMIT
from drivers.local_vision.sensor_harness import SensorHarness


def check_memory():
    require_headroom()
    if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
        raise SystemExit("D1 branch memory limit reached")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fork_policy(policy):
    # The D1 weights and two inference sessions are read-only between sequential branches.
    # All temporal state, including the active intent and object tracks, is independent.
    h = policy.harness
    shared = (policy.model, h.detector.net, h.surface.net)
    return copy.deepcopy(policy, {id(obj): obj for obj in shared})


def replay_prefix(source, frame):
    commands = []
    hold = False
    previous = None
    for row in read_rows(source.with_suffix(".jsonl")):
        if row["observationFrame"] == frame:
            if previous is None:
                raise ValueError("A branch needs recorded pre-action history")
            return commands, previous, hold, row
        op = row["operator"]
        v = row["observation"]["vision"]
        speed = max(0, row["observation"]["vehicle"]["wheelSpeedMps"])
        closing = v["closingMps"]
        hold = queue_hold(hold, v["frontGapM"], speed, max(0, speed-closing) if closing is not None else 0)
        commands.append(dict(start=row["observationFrame"], end=op["frame"], command=row["command"],
                             odometerM=op["odometerM"], speedMph=op["speedMph"], collisions=op["collisions"],
                             peopleHit=op["contacts"]["peopleHit"], episodeId=op["episodeId"]))
        previous = row
    raise ValueError("Missing decision frame")


def rollout(page, policy, first, previous, frame, action, *, controls=15):
    policy.initial_alternative = action
    totals = outcome(frame, previous)
    evidence = []
    for i in range(controls):
        check_memory()
        if i:
            packet = page.evaluate("rec.observe()")
            jpeg, samples = base64.b64decode(packet["jpeg"]), packet["samples"]
        else:
            jpeg, samples = first
        cmd, _, _, detail = policy.decide(jpeg, samples)
        selected = detail["decisionInterval"]["maneuver"]
        if not i:
            if frame and not detail["answers"]:
                raise ValueError("No new native choice at onset")
            initial = detail
        shot = page.evaluate("c => rec.trialStep(c)", cmd)
        state = shot["info"]
        if any(state["actualCommand"][k] != v for k, v in cmd.items()):
            raise ValueError("Applied command differs from requested control")
        advance(totals, frame + i*12, state, previous, detail["modelInput"])
        ref = traffic(shot["traffic"])
        evidence.append(dict(choice=selected, command=cmd, frame=state["frame"],
                             clearance=shot["clearance"],
                             progressM=round(totals["routeProgressM"], 4),
                             gapM=min(99, round(ref.gap, 3)), personM=min(99, round(ref.person, 3)),
                             speedMph=round(state["speedMph"], 3), signal=ref.phase))
        if not frame:
            evidence[-1].update(modelCalled=detail["decisionInterval"]["modelCalled"],
                                inputSHA256=digest([detail["modelViewSHA256"], detail["modelInput"],
                                                    detail["modelQuery"]]))
        previous = state
        if state["disabled"] or state["atGoal"]:
            break
    totals["complete"] = totals["endFrame"] - frame == controls * 12
    return initial, dict(action=evidence[0]["choice"], outcome=totals, steps=evidence)


def compare(page, template, root, job, destination):
    directory = root / job["episode"]
    source = directory / "drive.mp4"
    run = json.loads(source.with_suffix(".result.json").read_text())
    if run["policyRevision"] != REVISION or run["trafficDensity"] != "moderate":
        raise ValueError("Incompatible policy or density")
    frame, alternative = job["frame"], job["action"]
    options = dict(seed=run["seed"], station=run.get("routeStartM", 0))
    itinerary = page.evaluate("o => rec.resetTrial(o)", options)
    harness = SensorHarness(itinerary)
    branch_from(page, harness, source, frame, require_headroom)
    commands, prior, hold, original = replay_prefix(source, frame)
    first = initial_exposure(source, frame)
    initial = page.evaluate("rec.trialState()")
    if initial["samples"] != first[1] or abs(initial["remainingM"]-prior["operator"]["remainingM"]) > 1e-4:
        raise ValueError("Vehicle state mismatch")
    policy = fork_policy(template)
    policy.harness = harness
    # The existing camera warm-start assigns new track IDs. Avoid carrying over stale IDs.
    history = prior["plannerState"].copy()
    history.pop("roadUserHistory", None)
    policy.restore(history)
    policy.queue_hold = hold
    page.evaluate("rec.observe()")
    before, base = rollout(page, fork_policy(policy), first, prior["operator"], frame, None)
    if alternative == base["action"] or alternative not in before["modelInput"]["feasiblePaths"]:
        raise ValueError("Proposed change is unavailable or already selected")
    page.evaluate("o => rec.resetTrial(o)", options)
    for index in range(0, len(commands), 100):
        page.evaluate("rows => rec.replay(rows)", commands[index:index+100])
    if digest(page.evaluate("rec.trialState()")) != digest(initial):
        raise ValueError("Traffic or instruments differ across branches")
    page.evaluate("rec.observe()")
    after, candidate = rollout(page, fork_policy(policy), first, prior["operator"], frame, alternative)
    keys = ["modelInput", "modelQuery", "modelViewSHA256", "answers"]
    if any(digest(before[k]) != digest(after[k]) for k in keys):
        raise ValueError("Different D1 inputs or prediction across branches")
    image = view(dict(before, inputSHA256=original["inputSHA256"], observationFrame=frame), first[0])
    trial = dict(job=job, seed=run["seed"], revision=REVISION, station=options["station"],
                 frame=frame, remainingM=initial["remainingM"], prefixSHA256=digest(commands),
                 recordedInputMatch=all(digest(before[k]) == digest(original[k]) for k in keys[:3]),
                 reference=initial["traffic"], startSHA256=digest(initial), trials=[base, candidate],
                 decision={k:before[k] for k in keys})
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "trial"
        folder.mkdir()
        dump(folder / "comparison.json", trial)
        (folder / "input.png").write_bytes(image)
        folder.rename(destination)
    return [(t["action"], round(t["outcome"]["routeProgressM"], 2)) for t in trial["trials"]]


def collect(url, root, schedule, output):
    cv2.setNumThreads(3)
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page(viewport={"width":1600, "height":900})
            page.route("**/model-film", lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"))
            page.goto(url.rstrip("/") + "/model-film")
            data = page.evaluate("""async () => {
                const {run} = await import('/scripts/nike-commute/film.js');
                window.rec = await run({modelDrive:true,trafficDensity:'moderate'});
                return rec.itinerary;
            }""")
            template = SensorPolicy(data)
            for job in read_rows(schedule):
                key = digest(job)[:16]
                if (output / key / "comparison.json").exists():
                    saved = json.loads((output / key / "comparison.json").read_text())
                    if saved["job"] != job or saved["revision"] != REVISION:
                        raise ValueError("Existing comparison belongs to another experiment")
                    continue
                print("Testing", job, flush=True)
                try:
                    result = compare(page, template, root, job, output / key)
                except ValueError as error:
                    print("Excluded", job, error, flush=True)
                    continue
                print(key, result, flush=True)
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    for name in ("root", "schedule", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    collect(args.url, args.root, args.schedule, args.output)
