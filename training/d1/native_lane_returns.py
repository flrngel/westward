"""Compare a real D1 continuation after each camera-admissible lane decision.

Only the first maneuver is assigned. D1 controls every subsequent free choice.
This file collects training and independent evaluation data, never benchmark drives.
"""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import cv2
from collect_commitment_returns import copy_driver, drive, measure, observe
from collect_fresh_choices import CollectionPolicy
from collect_lane_choices import SEEDS, KeepLane
from playwright.sync_api import sync_playwright

from drivers.local_vision.direct_policy import SensorPolicy
from drivers.local_vision.lane_decisions import actions
from drivers.local_vision.memory_pressure import (
    FOOTPRINT_LIMIT,
    footprint,
    require_headroom,
)


def identity(path):
    sums = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(path.glob("*.safetensors"))
    }
    if not sums:
        raise ValueError("Missing native checkpoint")
    return sums


def run_case(pg, native, origin, packet, target, seconds, checkpoint_hashes):
    source = packet["input"]
    seed, section, frame = source["seed"], source["section"], source["frame"]
    if (
        seed not in SEEDS
        or origin["seed"] != seed
        or origin["case"] != section
        or frame % 12
    ):
        raise ValueError("Wrong traffic prefix")
    dst = target / f"{seed}-{section}" / f"{frame:05}"
    dst.mkdir(parents=True, exist_ok=True)
    final = dst / "native.json"
    if final.exists():
        previous = json.loads(final.read_text())
        if (
            previous["checkpoint"] != checkpoint_hashes
            or previous["horizonSeconds"] != seconds
        ):
            raise ValueError("Incompatible previous native comparison")
        return
    it = pg.evaluate(
        "s=>rec.resetTrial(s)", {"seed": seed, "station": origin["originStation"]}
    )
    p = CollectionPolicy(it, random.Random(seed + section))
    p.decision_input_schema = "road"
    p.planner.compare_visible_lanes = True
    p.model = KeepLane()
    receipt = {
        "seed": seed,
        "section": section,
        "frame": frame,
        "horizonSeconds": seconds,
        "checkpoint": checkpoint_hashes,
        "matched": False,
    }
    for k in range(frame // 12 + 1):
        if k % 25 == 0:
            require_headroom()
            if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
                raise MemoryError("Native lane comparison exceeded its cap")
        rgb, bus = observe(pg)
        start = copy_driver(p) if k * 12 == frame else None
        cmd, _, _, row = p.decide(rgb, bus)
        if start is None:
            st = drive(pg, origin["command"][k] if k < len(origin["command"]) else cmd)
            if any(st["incidents"]):
                raise ValueError("The source prefix contains an incident")
            continue
        current = row["modelInput"]
        if (
            hashlib.sha256(rgb).hexdigest() != packet["audit"]["camera"]
            or row["modelViewSHA256"] != source["pixels"]
            or current != source["state"]
            or row["modelQuery"] != source["query"]
            or not row["decisionInterval"]["modelCalled"]
        ):
            receipt["exclusion"] = "unmatched source camera or native decision"
            break
        through, shifts = actions(source["menu"], current)
        if not through or not shifts:
            receipt["exclusion"] = "no paired through and lane option"
            break
        keep = max(
            through, key=lambda n: current["feasiblePaths"][n]["inThreeSecondsM"][1]
        )
        world = pg.evaluate("rec.trialState()")
        ref = world["remainingM"]
        odo = packet["audit"]["sourceOdometerM"]
        token = pg.evaluate("rec.saveTrainingView()")
        order = [*shifts, keep] if (seed + section) % 2 else [keep, *shifts]
        rows = {}
        try:
            for name in order:
                pg.evaluate("id=>rec.restoreTrainingView(id)", token)
                check, empty = observe(pg)
                if check != rgb or empty or pg.evaluate("rec.trialState()") != world:
                    receipt["exclusion"] = "unmatched branch exposure or physics"
                    break
                arm, im = measure(
                    pg, start, row, name, rgb, bus, ref, odo, seconds * 5, native
                )
                if (
                    im is None
                    or hashlib.sha256(im.tobytes()).hexdigest() != source["pixels"]
                ):
                    raise ValueError("Changed native fork image")
                trace = arm.pop("trace")
                if not any(arm["incidents"]) and not arm["nativeContinuationCalls"]:
                    arm["censored"] = "no subsequent native decision"
                if arm["ticks"] != seconds * 5 and not any(arm["incidents"]):
                    raise ValueError("Truncated native continuation")
                (dst / f"{name}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in trace)
                )
                rows[name] = arm
            else:
                receipt.update(
                    matched=True,
                    keep=keep,
                    shifts=shifts,
                    arms=rows,
                    order=order,
                    camera=packet["audit"]["camera"],
                    pixels=source["pixels"],
                )
        finally:
            pg.evaluate(
                "id=>{rec.restoreTrainingView(id);rec.releaseTrainingView(id)}", token
            )
        break
    final.write_text(json.dumps(receipt, indent=2))
    print(
        seed,
        section,
        frame,
        receipt["matched"],
        [
            (n, round(v["routeMeters"], 1), v["incidents"])
            for n, v in receipt.get("arms", {}).items()
        ],
        flush=True,
    )


def collect(url, clips, corpus, output, checkpoint, sections, seconds):
    if not (1 <= sections <= 20 and 5 <= seconds <= 65):
        raise ValueError("Invalid native lane collection bounds")
    digest = identity(checkpoint)
    cv2.setNumThreads(1)
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = b.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/native-lanes",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/native-lanes")
            plan = pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});return rec.itinerary}""",
                SEEDS[0],
            )
            model = SensorPolicy(
                plan, checkpoint=checkpoint, decision_input_schema="road"
            ).model
            for idx in range(sections):
                for seed in SEEDS:
                    root = corpus / f"{seed}-{idx}"
                    cases = sorted(root.glob("*/case.json"))
                    if not cases or not (root / "receipt.json").exists():
                        continue
                    # Decide the sample from chronology, without looking at either branch's return.
                    packet = json.loads(cases[0].read_text())
                    run_case(
                        pg,
                        model,
                        json.loads((clips / f"{seed}-{idx}.json").read_text()),
                        packet,
                        output,
                        seconds,
                        digest,
                    )
        finally:
            b.close()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for name in ("clips", "corpus", "output", "checkpoint"):
        a.add_argument(name, type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--sections", type=int, default=3)
    a.add_argument("--seconds", type=int, default=30)
    collect(**vars(a.parse_args()))
