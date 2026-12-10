"""Measure whether an early three-second throttle lift saves time behind a visibly slowing leader."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import cv2
from collect_commitment_returns import drive, observe
from collect_fresh_choices import CollectionPolicy
from collect_lane_choices import KeepLane
from lasting_lane_fit import endpoint, timing
from playwright.sync_api import sync_playwright

from drivers.local_vision.lane_flow import forecast, pack
from drivers.local_vision.lane_traffic import lane_evidence
from drivers.local_vision.memory_pressure import footprint, require_headroom

SEEDS = {
    "train": (155017, 155027, 155047, 155069),
    "validation": (155081, 155089),
    "test": (155099, 155119),
}
SITES = (0, 430, 1050, 2120, 3610, 6370, 8990, 11020, 12330)
EMPTY = {"nearestClearanceM": None, "nearestPaceMps": None, "observedVehicles": 0}


def candidate(row, model):
    scene = row["roadScene"]
    state = row["modelInput"]
    bus = state["vehicle"]
    v = bus["wheelSpeedMps"]
    if not 4 < v or abs(bus["yawRateDegS"]) > 7 or abs(bus["rackDeg"]) > 7:
        return
    if not {"proceed", "slow_for_traffic", "follow"}.intersection(
        state["feasiblePaths"]
    ):
        return
    if (
        scene["crosswalk"]
        or state["road"].get("occludedSides")
        or (scene["junction"] and abs(scene["junction"]["distanceM"]) < 18)
    ):
        return
    way = next(
        (w for w in scene["map"]["laneOptions"] if w["range"][0] <= 1 < w["range"][1]),
        None,
    )
    if way is None:
        return
    own = lane_evidence(scene["actors"], scene["lane"], 0, way["pitch"])
    g, u = own["nearestClearanceM"], own["nearestPaceMps"]
    if g is None or u is None or not 4 < g < 35 or u <= 2.2:
        return
    # Only use visible current-lane vehicles. No empty adjacent lane is inferred.
    pair = {"current": own, "adjacent": EMPTY}
    pred = forecast(state, pair, 0, model)
    if pred is not None and u - pred > 1.5:
        return pair, pred


def site(pg, out, seed, index, model, digest, seconds):
    dest = out / f"{seed}-{index}"
    dest.mkdir(exist_ok=True)
    receipt = dest / "receipt.json"
    if receipt.is_file():
        old = json.loads(receipt.read_text())
        if old["forecastSHA256"] != digest or old["searchSeconds"] != seconds:
            raise ValueError("Different collection settings")
        return
    origin = SITES[index]
    itinerary = pg.evaluate("v=>rec.resetTrial(v)", {"seed": seed, "station": origin})
    p = CollectionPolicy(itinerary, random.Random(seed + index))
    p.model = KeepLane()
    p.decision_input_schema = "road"
    replay = []
    result = {
        "seed": seed,
        "section": index,
        "originStationM": origin,
        "forecastSHA256": digest,
        "searchSeconds": seconds,
        "matched": False,
    }
    for t in range(5 * seconds):
        if t % 20 == 0:
            require_headroom()
            if footprint(os.getpid()) > 4 * 1024**3:
                raise MemoryError("Coasting collection exceeded four GiB")
        rgb, bus = observe(pg)
        if len(bus) != (1 if t == 0 else 12):
            raise ValueError("Missing instrument samples")
        p.model.image = None
        cmd, _, _, row = p.decide(rgb, bus)
        accepted = (
            candidate(row, model) if t >= 10 and p.model.image is not None else None
        )
        if accepted:
            pair, pred = accepted
            pixels = hashlib.sha256(p.model.image.tobytes()).hexdigest()
            if pixels != row["modelViewSHA256"]:
                raise ValueError("Changed model montage")
            before = pg.evaluate("rec.trialState()")
            args = [
                0,
                row["observation"]["routeEstimate"]["stationM"],
                False,
                180,
                True,
            ]
            first = pg.evaluate("v=>rec.compareLane(...v)", args)
            args[2] = True
            second = pg.evaluate("v=>rec.compareLane(...v)", args)
            if (
                first != second
                or first["frame"] != t * 12
                or before != pg.evaluate("rec.trialState()")
            ):
                raise ValueError("Branch order or restored state changed")
            image = dest / "choice.png"
            p.model.image.save(image)
            inp = {
                "seed": seed,
                "section": index,
                "frame": t * 12,
                "menu": list(row["modelInput"]["feasiblePaths"]),
                "state": row["modelInput"],
                "query": row["modelQuery"],
                "image": str(image.relative_to(out)),
                "pixels": pixels,
            }
            a, b = [endpoint(first[n], False) for n in ("keep", "lift")]
            both = a["valid"] and b["valid"]
            result.update(
                matched=True,
                input=inp,
                pair=pair,
                forecastMps=pred,
                actualCameraSHA256=hashlib.sha256(rgb).hexdigest(),
                arms=first,
                verifiedReplayOrder=True,
                prefixCommands=replay,
                cleanBoth=both,
                deltaM=b["progress"] - a["progress"] if both else None,
                timeSavedS=timing(first["keep"], first["lift"]) if both else None,
            )
            break
        applied = drive(pg, cmd)
        replay.append(cmd)
        if any(applied["incidents"]):
            result["sourceIncident"] = applied["incidents"]
            break
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(result) + "\n")
    tmp.replace(receipt)
    print(
        seed,
        index,
        result["matched"],
        result.get("deltaM"),
        result.get("timeSavedS"),
        flush=True,
    )


def run(url, out, forecast_file, seconds):
    if not 1 <= seconds <= 90:
        raise ValueError("Invalid camera search duration")
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    data = forecast_file.read_bytes()
    model = pack(json.loads(data))
    digest = hashlib.sha256(data).hexdigest()
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = b.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/coasting",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/coasting")
            pg.evaluate(
                """async()=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed:155017})}"""
            )
            for i in range(len(SITES)):
                for seed in (
                    155017,
                    155081,
                    155099,
                    155027,
                    155089,
                    155119,
                    155047,
                    155069,
                ):
                    site(pg, out, seed, i, model, digest, seconds)
        finally:
            b.close()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("out", type=Path)
    a.add_argument("forecast_file", type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--seconds", type=int, default=42)
    run(**vars(a.parse_args()))
