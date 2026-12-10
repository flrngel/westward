"""Recover native camera decisions from measured lane trials, including decisions to continue a transfer."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import cv2
from playwright.sync_api import sync_playwright

from collect_commitment_returns import drive, observe
from collect_fresh_choices import CollectionPolicy
from collect_lane_choices import KeepLane, SEEDS
from drivers.local_vision.memory_pressure import (
    FOOTPRINT_LIMIT,
    footprint,
    require_headroom,
)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


class Recorded:
    def system_one(self, state, query, media):
        menu = state["feasiblePaths"]
        if self.choice not in menu:
            raise ValueError("The original decision is no longer offered")
        self.image = media[0]
        return {
            "answers": {
                "maneuver": {
                    "choice": self.choice,
                    "probabilities": {k: float(k == self.choice) for k in menu},
                }
            }
        }


def recover(pg, clips, case, arm, output):
    receipt = json.loads((case / "native.json").read_text())
    seed, section, frame = (receipt[k] for k in ("seed", "section", "frame"))
    source = json.loads((clips / f"{seed}-{section}.json").read_text())
    origin = json.loads((case / "observation.json").read_text())
    tape = (case / f"{arm}.jsonl").read_bytes()
    steps = [json.loads(l) for l in tape.splitlines()]
    if (
        not receipt.get("matched")
        or not receipt.get("freshObservations")
        or seed not in SEEDS
        or (source["seed"], source["case"]) != (seed, section)
        or (origin["frame"], origin["seed"], origin["section"])
        != (frame, seed, section)
        or len(steps) != receipt["arms"][arm]["ticks"]
        or frame % 12
    ):
        raise ValueError(
            "Require a complete matched native trial on independent traffic"
        )
    dst = output / f"{seed}-{section}" / f"{frame:05}" / arm
    dst.mkdir(parents=True, exist_ok=True)
    final = dst / "verified.json"
    if final.exists():
        if json.loads(final.read_text())["traceSHA256"] != sha(tape):
            raise ValueError("A verified source trace changed")
        return
    plan = pg.evaluate(
        "s=>rec.resetTrial(s)", dict(seed=seed, station=source["originStation"])
    )
    policy = CollectionPolicy(plan, random.Random(seed + section))
    policy.decision_input_schema = "road"
    policy.planner.compare_visible_lanes = True
    policy.model = KeepLane()
    sink = Recorded()
    found = []
    for k in range(frame // 12 + len(steps)):
        if k % 30 == 0:
            require_headroom()
            if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
                raise MemoryError("Camera replay exceeded its footprint cap")
        rgb, bus = observe(pg)
        f = 12 * k
        if f < frame:
            cmd, *unused = policy.decide(rgb, bus)
            st = drive(pg, source["command"][k] if k < len(source["command"]) else cmd)
            if any(st["incidents"]):
                raise ValueError("Source prefix contained an incident")
            continue
        i = (f - frame) // 12
        old = steps[i]
        policy.model = sink
        sink.choice = old["maneuver"]
        cmd, _, _, r = policy.decide(rgb, bus)
        iv = r["decisionInterval"]
        state = r["modelInput"]
        if (
            r["modelViewSHA256"] != old["pixels"]
            or cmd != old["command"]
            or any(
                iv[a] != old[b]
                for a, b in (
                    ("modelCalled", "modelCalled"),
                    ("authority", "authority"),
                    ("newInterval", "newEvent"),
                    ("maneuver", "maneuver"),
                )
            )
        ):
            raise ValueError(f"Native decision or image drifted at {f}")
        if i == 0 and (
            sha(rgb) != receipt["camera"]
            or state != origin["state"]
            or r["modelQuery"] != origin["query"]
            or old["pixels"] != origin["pixels"]
        ):
            raise ValueError("Native branch origin changed")
        if i and iv["modelCalled"] and "abort_change" in state["feasiblePaths"]:
            if sha(sink.image.tobytes()) != old["pixels"]:
                raise ValueError("Wrong sensor montage")
            place = dst / str(f)
            place.mkdir(exist_ok=True)
            sink.image.save(place / "camera.png")
            payload = {
                "state": state,
                "query": r["modelQuery"],
                "menu": list(state["feasiblePaths"]),
                "pixels": old["pixels"],
                "image": "camera.png",
            }
            (place / "input.json").write_text(json.dumps(payload) + "\n")
            found.append(
                {
                    "frame": f,
                    "index": i,
                    "selected": sink.choice,
                    "menu": list(state["feasiblePaths"]),
                    "secondsRemaining": (len(steps) - i) / 5,
                    "cameraSHA256": sha(rgb),
                }
            )
        post = drive(pg, cmd)
        if any(
            post[key] != old[key]
            for key in (
                "frame",
                "incidents",
                "odometerM",
                "remainingM",
                "closestPerson",
                "closestVehicle",
            )
        ):
            raise ValueError(f"Traffic or vehicle pose drifted at {f}")
    final.write_text(
        json.dumps(
            {
                "seed": seed,
                "section": section,
                "originFrame": frame,
                "arm": arm,
                "traceSHA256": sha(tape),
                "checkpoint": receipt["checkpoint"],
                "verifiedTicks": len(steps),
                "events": found,
            },
            indent=2,
        )
    )
    print(seed, section, frame, arm, len(steps), len(found), flush=True)


def run(url, clips, archive, output, seed, section, arm):
    cv2.setNumThreads(1)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = browser.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/recover-transfers",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/recover-transfers")
            pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');
              window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})}""",
                SEEDS[0],
            )
            for path in sorted(archive.glob("*/*/native.json")):
                q = json.loads(path.read_text())
                if (
                    not q.get("matched")
                    or (seed is not None and seed != q["seed"])
                    or (section is not None and section != q["section"])
                ):
                    continue
                for branch in q["order"]:
                    if arm is None or arm == branch:
                        recover(pg, clips, path.parent, branch, output)
        finally:
            browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    for name in ("clips", "archive", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--section", type=int)
    p.add_argument("--arm")
    run(**vars(p.parse_args()))
