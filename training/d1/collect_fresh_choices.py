"""Collect model-ready camera choices on new traffic seeds with an explicit sampling policy."""

import argparse
import base64
import hashlib
import json
import random
import sys
from pathlib import Path

import cv2
from playwright.sync_api import sync_playwright

from drivers.local_vision.direct_policy import SensorPolicy
from drivers.local_vision.sensor_harness import SensorHarness
from drivers.local_vision.trajectory_planner import TrajectoryPlanner
from drivers.local_vision.temporal_scene import RoadUserHistory
from drivers.local_vision.decision_interval import DecisionInterval
from drivers.local_vision.memory_pressure import require_headroom, footprint
import os

SEEDS = (11003, 13901, 18211, 22307, 26513, 30703, 35419, 39047)
ACTIONS = {
    "proceed",
    "approach_stop",
    "approach_junction",
    "creep",
    "slow_for_traffic",
    "approach_crosswalk",
}


class Sampler:
    """Choose an exploration action from the same checked camera paths. No D1 weights are loaded."""

    def __init__(self, rng):
        self.rng = rng
        self.image = None

    def system_one(self, state, query, media):
        self.image = media[0]
        ps = state["feasiblePaths"]
        names = list(ps)
        progressing = [n for n in names if n != "yield"]
        if self.rng.random() < 0.08:
            n = self.rng.choice(names)
        else:
            n = max(progressing or names, key=lambda k: ps[k]["inThreeSecondsM"][1])
        return {
            "answers": {
                "maneuver": {
                    "choice": n,
                    "probabilities": {k: float(k == n) for k in names},
                }
            }
        }


class CollectionPolicy(SensorPolicy):
    def __init__(self, itinerary, rng, harness=None):
        self.harness = harness if harness is not None else SensorHarness(itinerary)
        self.queue_hold = False
        self.planner = TrajectoryPlanner()
        self.road_users = RoadUserHistory()
        self.intent = DecisionInterval()
        self.clear_since = None
        self.recent_context = []
        self.initial_alternative = None
        self.model = Sampler(rng)


def stations(itinerary):
    # Use static navigation alone to sample urban lights, intersections and uninterrupted traffic.
    line = sorted(set(round(z) for z in itinerary["lights"] if 250 < z < 13600))
    junction = sorted(
        set(
            round(i["station"])
            for i in itinerary["junctions"]
            if 300 < i["station"] < 13800
        )
    )
    sites = []
    for seq in (line, junction):
        for frac in (0.04, 0.21, 0.46, 0.68, 0.88):
            if seq:
                v = seq[min(len(seq) - 1, int(frac * len(seq)))]
                if all(abs(v - z) > 110 for z in sites):
                    sites.append(v)
    return sites


def collect(page, out, idx, seed, station, seconds):
    folder = out / f"{seed}-{idx:02}"
    if (folder / "receipt.json").exists():
        return
    folder.mkdir(exist_ok=True, parents=True)
    it = page.evaluate("v=>window.rec.resetTrial(v)", dict(seed=seed, station=station))
    policy = CollectionPolicy(it, random.Random(seed + idx * 127))
    previous = {}
    selections = 0
    sampled = 0
    with (
        (folder / "trace.jsonl").open("w") as trace,
        (folder / "choices.jsonl").open("w") as cases,
        (folder / "operator.jsonl").open("w") as referee,
    ):
        for step in range(seconds * 5):
            if step % 48 == 0:
                require_headroom()
                if footprint(os.getpid()) > 4 * 1024**3:
                    raise RuntimeError(
                        "Fresh camera collector exceeded its memory budget"
                    )
            exp = page.evaluate("window.rec.observe()")
            jpeg = base64.b64decode(exp["jpeg"])
            samples = exp["samples"]
            policy.model.image = None
            cmd, _, _, record = policy.decide(jpeg, samples)
            si = record["modelInput"]
            query = record["modelQuery"]
            sc = record["roadScene"]
            event = record["decisionInterval"]
            frame = step * 12
            names = tuple(si["feasiblePaths"])
            im = policy.model.image
            if event["modelCalled"]:
                sampled += 1
            if (
                len(names) == 2
                and names[0] == "yield"
                and names[1] in ACTIONS
                and im is not None
                and frame - previous.get(names, -500) >= 48
                and selections < 24
            ):
                previous[names] = frame
                selections += 1
                selected = next(
                    q for q in sc["plans"] if q["name"] == names[1] and q["allowed"]
                )
                imgpath = folder / f"{frame:06}.png"
                im.save(imgpath)
                (folder / f"{frame:06}.jpg").write_bytes(jpeg)
                pixels = hashlib.sha256(im.tobytes()).hexdigest()
                if pixels != record["modelViewSHA256"]:
                    raise ValueError("Captured query image changed")
                case = dict(
                    seed=seed,
                    section=idx,
                    frame=frame,
                    station=record["observation"]["routeEstimate"]["stationM"],
                    image=str(imgpath.relative_to(out)),
                    pixels=pixels,
                    state=si,
                    query=query,
                    menu=names,
                    exposureSHA256=hashlib.sha256(jpeg).hexdigest(),
                    target=selected["targetMps"],
                    preview=selected["path"],
                    stop=sc["stopPositionM"],
                    action=names[1],
                )
                cases.write(json.dumps(case, separators=(",", ":")) + "\n")
                measured = page.evaluate("window.rec.trialState().traffic")
                referee.write(
                    json.dumps(
                        dict(
                            frame=frame,
                            actors=[
                                [a["actorId"], a["kind"], *a["center"], a["axisDeg"]]
                                for a in measured["actors"]
                            ],
                        ),
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            # Only the outer recorder receives the operator's post-step receipt. The policy already acted.
            state = page.evaluate("c=>window.rec.trialStep(c).info", cmd)
            trace.write(
                json.dumps(
                    dict(
                        frame=frame,
                        samples=samples,
                        command=cmd,
                        odometerM=state["odometerM"],
                        speedMph=state["speedMph"],
                        endFrame=state["frame"],
                    ),
                    separators=(",", ":"),
                )
                + "\n"
            )
            if (
                state["disabled"]
                or state["contacts"]["contacts"]
                or state["collisions"]
                or state["motion"] != "road"
                or state["atGoal"]
            ):
                break
    receipt = dict(
        source="camera exploration policy",
        seed=seed,
        section=idx,
        startM=station,
        density="moderate",
        frames=state["frame"],
        choices=selections,
        explorationCalls=sampled,
    )
    (folder / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(seed, idx, station, state["frame"], selections, flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("output", type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--seconds", type=int, default=24)
    a.add_argument("--sections", type=int, default=7)
    a.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = a.parse_args()
    if not set(args.seeds) <= set(SEEDS):
        raise ValueError("Use the registered fresh train and evaluation seeds")
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/collect-choices",
                lambda route: route.fulfill(
                    content_type="text/html", body="<canvas></canvas>"
                ),
            )
            page.goto(args.url.rstrip("/") + "/collect-choices")
            it = page.evaluate("""async ()=>{const {run}=await import('/scripts/nike-commute/film.js');
                window.rec=await run({modelDrive:true,trafficDensity:'moderate',seed:11003});return rec.itinerary}""")
            sites = stations(it)
            for seed in args.seeds:
                rng = random.Random(seed + 710)
                order = sites.copy()
                rng.shuffle(order)
                for idx, site in enumerate(order[: args.sections]):
                    collect(
                        page,
                        out,
                        idx,
                        seed,
                        max(0, site - rng.choice((28, 48, 67, 95))),
                        args.seconds,
                    )
        finally:
            browser.close()


if __name__ == "__main__":
    main()
