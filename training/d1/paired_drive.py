"""Run independent base and checkpoint drives from the same traffic seed and route station."""

import argparse
import base64
import gc
import hashlib
import json
from pathlib import Path

import cv2
import mlx.core as mx
from playwright.sync_api import sync_playwright

from branch_decisions import ROOT, REVISION, SensorPolicy, digest, rollout
from decision_dataset import dump
from drivers.local_vision.maneuver_head import WEIGHTS


def drive(page, url, options, controls, checkpoint):
    # Rebuild the scene for both runs. Reusing a moved renderer can change
    # the first camera exposure even when traffic and instruments match.
    page.route("**/model-film", lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"))
    page.goto(url.rstrip("/") + "/model-film")
    route = page.evaluate("""async o => {
        const {run} = await import('/scripts/nike-commute/film.js');
        window.rec = await run({modelDrive:true,trafficDensity:'moderate',seed:o.seed,routeStartM:o.station});
        return rec.itinerary;
    }""", options)
    initial = page.evaluate("rec.trialState()")
    driver = SensorPolicy(route, checkpoint=checkpoint)
    camera = page.evaluate("rec.observe()")
    first = base64.b64decode(camera["jpeg"]), camera["samples"]
    previous = dict(remainingM=initial["remainingM"], odometerM=0, collisions=0, contacts=dict(contacts=0, peopleHit=0))
    _, trial = rollout(page, driver, first, previous, 0, None, controls=controls)
    trial["startSHA256"] = digest(initial)
    trial["modelCalls"] = sum(s["modelCalled"] for s in trial["steps"])
    trial["closest"] = {kind: min((s["clearance"][kind] for s in trial["steps"]), key=lambda x: x["gapM"])
                        for kind in ("person", "vehicle")}
    return trial


def compare(base, candidate):
    if base["startSHA256"] != candidate["startSHA256"]:
        raise ValueError("Initial traffic or instruments differ")
    change = None
    for a, b in zip(base["steps"], candidate["steps"]):
        if a["inputSHA256"] != b["inputSHA256"]:
            raise ValueError(f"Inputs diverged before any maneuver change at frame {a['frame']}")
        if a["choice"] != b["choice"] or a["command"] != b["command"]:
            change = dict(frame=a["frame"]-12, base=a["choice"], candidate=b["choice"],
                          inputSHA256=a["inputSHA256"])
            break
    return change


def evaluate(url, checkpoint, seed, station, seconds, output):
    if output.exists() or seconds <= 0:
        raise ValueError("Provide a new output file and a positive duration")
    options = dict(seed=seed, station=station)
    weights = hashlib.sha256((checkpoint / WEIGHTS).read_bytes()).hexdigest()
    result = dict(simulatorVersion=json.loads((ROOT / "package.json").read_text())["version"],
                  revision=REVISION, checkpointSHA256=weights, trafficDensity="moderate",
                  **options, seconds=seconds)
    cv2.setNumThreads(3)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            for name, source in (("base", None), ("candidate", checkpoint)):
                page = browser.new_page(viewport={"width": 1600, "height": 900})
                trial = drive(page, url, options, seconds * 5, source)
                page.close()
                result[name] = trial
                print(name, trial["outcome"], flush=True)
                gc.collect()
                mx.clear_cache()
        finally:
            browser.close()
    if weights != hashlib.sha256((checkpoint / WEIGHTS).read_bytes()).hexdigest():
        raise ValueError("The checkpoint changed during the experiment")
    try:
        result["firstChange"] = compare(result["base"], result["candidate"])
    except ValueError as error:
        result["invalidPair"] = str(error)
        dump(output, result)
        raise
    dump(output, result)
    print("First change", result["firstChange"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("station", type=int)
    parser.add_argument("seconds", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.url, args.checkpoint, args.seed, args.station, args.seconds, args.output)
