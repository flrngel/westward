"""Collect paired camera-in-the-loop decisions that last until the next actual intent event."""

import argparse
import base64
import copy
import hashlib
import json
import os
import random
from pathlib import Path

import cv2
from collect_fresh_choices import ACTIONS, CollectionPolicy, stations
from playwright.sync_api import sync_playwright

from drivers.local_vision.memory_pressure import (
    FOOTPRINT_LIMIT,
    footprint,
    require_headroom,
)
from drivers.local_vision.direct_policy import SensorPolicy
from drivers.local_vision.drive import REVISION
from drivers.local_vision.sensor_harness import RouteEstimate

SPLITS = {
    "train": (17011, 19913, 23203, 26003),
    "validation": (28607, 31469),
    "test": (34403, 37813),
}
TURN_SPLITS = {
    "train": (77213, 79133, 81019, 83009),
    "validation": (85009, 87011),
    "test": (89017, 91009),
}
NATIVE_SPLITS = {
    "train": (93113, 95003, 97007, 99013),
    "validation": (101009, 103001),
    "test": (105019, 107021),
}
HORIZON = 50


def turn_sites(itinerary):
    # The normal in-car navigation computes these from the pre-trip route.
    # A shallow left bend supplies comparisons with a full intersection turn.
    return [
        float(s)
        for s, angle, _ in sorted(RouteEstimate(itinerary).turns, key=lambda x: x[1])
        if angle < -20 and s > 80
    ]


def near_left_turn(state):
    turn = state["navigation"]["nextTurn"] or {}
    return (
        turn.get("direction") == "left"
        and 1 <= turn["distanceM"] <= 32
        and state["road"]["signalForOurApproach"] not in ("red", "amber")
    )


class Continuation:
    """Common camera policy after the one assigned action."""

    def __init__(self, action, native=None):
        self.native = native
        self.native_calls = 0
        self.first = action
        self.image = None

    def system_one(self, state, query, media):
        paths = state["feasiblePaths"]
        if self.first is not None:
            pick = self.first
            if pick not in paths:
                raise ValueError("Unmatched camera choice")
            self.first = None
            self.image = media[0].copy()
        elif self.native is not None:
            self.native_calls += 1
            return self.native.system_one(state, query, media=media)
        else:
            straight = [n for n in paths if n in ACTIONS]
            if not straight:
                straight = [n for n in paths if n != "yield"]
            pick = max(
                straight or ["yield"], key=lambda n: paths[n]["inThreeSecondsM"][1]
            )
        return {
            "answers": {
                "maneuver": {
                    "choice": pick,
                    "probabilities": {n: float(n == pick) for n in paths},
                }
            }
        }


def copy_driver(policy, native=None):
    # Inference is sequential. setInput()/run() always receives the current
    # camera tensor, while every temporal track and semantic output is private.
    surface, detector = policy.harness.surface, policy.harness.detector
    shared = (surface.net, surface.pixels, detector.net, detector.grid, detector.stride)
    return copy.deepcopy(policy, {id(x): x for x in (*shared, native) if x is not None})


def observe(page):
    packet = page.evaluate("rec.observe()")
    return base64.b64decode(packet["jpeg"]), packet["samples"]


def drive(page, command):
    return page.evaluate(
        """c=>{const {info,clearance}=rec.trialStep(c);return {
      frame:info.frame,odometerM:info.odometerM,remainingM:info.remainingM,
      incidents:[info.collisions,info.contacts.contacts,info.contacts.peopleHit,
        Number(info.disabled),Number(info.motion!=='road'),
        info.signalCrossings.filter(x=>x.aspect==='red').length],
      closestVehicle:clearance.vehicle.gapM,closestPerson:clearance.person.gapM};}""",
        command,
    )


def measure(
    page, start, source, arm, jpeg, bus, physical, origin, limit=HORIZON, native=None
):
    policy = copy_driver(start, native)
    policy.model = Continuation(arm, native)
    receipt = []
    hits = [0] * 6
    closest = [99.0, 99.0]
    next_event = None
    distance_at_event = None
    for i in range(limit):
        if i:
            jpeg, bus = observe(page)
        cmd, _, _, r = policy.decide(jpeg, bus)
        if i == 0:
            if any(
                r[k] != source[k]
                for k in ("modelInput", "modelQuery", "modelViewSHA256")
            ):
                raise ValueError("Policy state differs between the two counterfactuals")
            if r["decisionInterval"]["maneuver"] != arm:
                raise ValueError("Assigned action not applied")
        elif next_event is None and r["decisionInterval"]["newInterval"]:
            next_event = i
            distance_at_event = receipt[-1]["odometerM"] - origin
        st = drive(page, cmd)
        hits = [max(a, b) for a, b in zip(hits, st["incidents"], strict=True)]
        closest = [
            min(closest[0], st["closestVehicle"]),
            min(closest[1], st["closestPerson"]),
        ]
        receipt.append(
            {
                "frame": st["frame"],
                "odometerM": st["odometerM"],
                "remainingM": st["remainingM"],
                "pixels": r["modelViewSHA256"],
                "maneuver": r["decisionInterval"]["maneuver"],
                "newEvent": r["decisionInterval"]["newInterval"],
                "authority": r["decisionInterval"]["authority"],
                "modelCalled": r["decisionInterval"]["modelCalled"],
                "incidents": st["incidents"],
                "closestVehicle": st["closestVehicle"],
                "closestPerson": st["closestPerson"],
                "command": cmd,
            }
        )
        if any(hits):
            break
    last = receipt[-1]
    wheel = last["odometerM"] - origin
    gain = physical - last["remainingM"]
    return {
        "name": arm,
        "nativeContinuationCalls": policy.model.native_calls,
        "ticks": len(receipt),
        "committedTicks": next_event if next_event is not None else len(receipt),
        "firstCommitMeters": distance_at_event
        if distance_at_event is not None
        else wheel,
        "wheelMeters": wheel,
        "routeMeters": gain,
        "consistentRoute": abs(gain) <= wheel + 2 and gain >= -1.5,
        "incidents": hits,
        "closestVehicle": closest[0],
        "closestPerson": closest[1],
        "trace": receipt,
    }, policy.model.image


def episode(
    page,
    out,
    seed,
    section,
    site,
    max_cases,
    seconds,
    curriculum="mixed",
    native=None,
    identity=None,
):
    dst = out / f"{seed}-{section:02}"
    dst.mkdir(exist_ok=True)
    if (dst / "episode.json").exists():
        previous = json.loads((dst / "episode.json").read_text())
        if (
            previous.get("nativeIdentity") != identity
            or previous.get("curriculum", "mixed") != curriculum
        ):
            raise ValueError(
                "Existing training episode belongs to a different camera policy"
            )
        return
    plan = page.evaluate("s=>rec.resetTrial(s)", {"station": site, "seed": seed})
    policy = CollectionPolicy(plan, random.Random(seed + section * 127))
    policy.decision_input_schema = "road"
    if native is not None:
        policy.model = native
    found = 0
    prior = -50
    physical = page.evaluate("rec.trialState().remainingM")
    wheel = 0.0
    checks = 0
    cases = []
    excluded = None
    tape = []
    approached_turn = False
    for k in range(seconds * 5):
        if k % 20 == 0:
            require_headroom()
            if footprint(os.getpid()) >= (
                FOOTPRINT_LIMIT if native is not None else 4 * 1024**3
            ):
                raise RuntimeError("Collection exceeded memory limit")
        jpeg, bus = observe(page)
        candidate = k - prior >= 6 and k % 2 == 0 and found < max_cases
        before = copy_driver(policy, native) if candidate else None
        cmd, _, _, r = policy.decide(jpeg, bus)
        menu = list(r["modelInput"]["feasiblePaths"])
        if curriculum == "left-turns":
            turn = r["modelInput"]["navigation"]["nextTurn"] or {}
            at_turn = turn.get("direction") == "left" and turn["distanceM"] < 52
            if approached_turn and not at_turn:
                break
            approached_turn |= at_turn
        if (
            candidate
            and (curriculum != "left-turns" or near_left_turn(r["modelInput"]))
            and r["decisionInterval"]["modelCalled"]
            and len(menu) == 2
            and menu[0] == "yield"
            and menu[1] in ACTIONS
            and r["modelInput"]["feasiblePaths"][menu[1]]["targetMph"] > 1.1
        ):
            case = dst / f"{k:03}"
            case.mkdir(exist_ok=True)
            saved = page.evaluate("rec.saveTrainingView()")
            world = page.evaluate("rec.trialState()")
            arms = {}
            try:
                for act in menu:
                    page.evaluate("id=>rec.restoreTrainingView(id)", saved)
                    a, unread = observe(page)
                    if a != jpeg or unread:
                        excluded = {
                            "frame": k * 12,
                            "at": act,
                            "reason": "RGB or instrument mismatch",
                        }
                        (case / "original.jpg").write_bytes(jpeg)
                        (case / "restored.jpg").write_bytes(a)
                        break
                    arms[act], im = measure(
                        page, before, r, act, jpeg, bus, physical, wheel, native=native
                    )
                    if (
                        im is None
                        or hashlib.sha256(im.tobytes()).hexdigest()
                        != r["modelViewSHA256"]
                    ):
                        raise ValueError("Wrong native montage")
                    if (
                        act == r["decisionInterval"]["maneuver"]
                        and arms[act]["trace"][0]["command"] != cmd
                    ):
                        raise ValueError(
                            "Replayed natural decision changed pedals or steering"
                        )
                    if act == menu[0]:
                        im.save(case / "choice.png")
                if excluded is None:
                    page.evaluate("id=>rec.restoreTrainingView(id)", saved)
                    final_jpeg, unread = observe(page)
                    if final_jpeg != jpeg or unread:
                        excluded = {
                            "frame": k * 12,
                            "at": "final restore",
                            "reason": "RGB or instrument mismatch",
                        }
                        (case / "original.jpg").write_bytes(jpeg)
                        (case / "restored.jpg").write_bytes(final_jpeg)
            finally:
                page.evaluate(
                    "id=>{rec.restoreTrainingView(id);rec.releaseTrainingView(id)}",
                    saved,
                )
            if page.evaluate("rec.trialState()") != world:
                raise ValueError("Instrument or traffic state changed")
            if excluded is not None:
                (case / "excluded.json").write_text(json.dumps(excluded))
                break
            checks += 1
            (case / "camera.jpg").write_bytes(jpeg)
            row = {
                "seed": seed,
                "section": section,
                "frame": k * 12,
                "menu": menu,
                "state": r["modelInput"],
                "query": r["modelQuery"],
                "image": str((case / "choice.png").relative_to(out)),
                "pixels": r["modelViewSHA256"],
                "cameraSHA256": hashlib.sha256(jpeg).hexdigest(),
                "sourceManeuver": r["decisionInterval"]["maneuver"],
            }
            (case / "choice.json").write_text(json.dumps(row))
            (case / "trials.json").write_text(json.dumps(arms))
            cases.append(k)
            found += 1
            prior = k
        st = drive(page, cmd)
        tape.append(
            {
                "observationFrame": k * 12,
                "exposure": hashlib.sha256(jpeg).hexdigest(),
                "command": cmd,
                "state": st,
            }
        )
        wheel = st["odometerM"]
        physical = st["remainingM"]
        if any(st["incidents"]) or found >= max_cases:
            break
    (dst / "controls.json").write_text(json.dumps(tape))
    (dst / "episode.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "section": section,
                "site": site,
                "checks": checks,
                "excludedEnd": excluded,
                "cases": cases,
                "origin": "native D1"
                if native is not None
                else "onboard camera exploration",
                "nativeIdentity": identity,
                "curriculum": curriculum,
                "branchPolicy": "fixed first choice then native D1"
                if native is not None
                else "fixed first choice then shared reactive camera policy",
                "horizonTicks": HORIZON,
            }
        )
    )
    print(seed, section, cases, round(wheel, 1), flush=True)


def run(url, out, limit, max_cases, seconds, site_count, curriculum, checkpoint=None):
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = br.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/commitment-returns",
                lambda route: route.fulfill(
                    content_type="text/html", body="<canvas></canvas>"
                ),
            )
            page.goto(url.rstrip("/") + "/commitment-returns")
            itinerary = page.evaluate("""async()=>{const {run}=await import('/scripts/nike-commute/film.js');
            window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed:17011});
            return rec.itinerary;}""")
            sites = (
                turn_sites(itinerary)
                if curriculum == "left-turns"
                else stations(itinerary)
            )
            split = TURN_SPLITS if curriculum == "left-turns" else SPLITS
            native = None
            identity = None
            if checkpoint is not None:
                shards = sorted(checkpoint.glob("*.safetensors"))
                if not shards:
                    raise ValueError("Missing checkpoint")
                digest = hashlib.sha256()
                for shard in shards:
                    with shard.open("rb") as f:
                        digest.update(hashlib.file_digest(f, "sha256").digest())
                identity = {
                    "revision": REVISION,
                    "checkpointSHA256": digest.hexdigest(),
                    "decisionInputSchema": "road",
                }
                native = SensorPolicy(
                    itinerary, checkpoint=checkpoint, decision_input_schema="road"
                ).model
                split = NATIVE_SPLITS
                if curriculum == "mixed":
                    urban = stations(itinerary)
                    left = turn_sites(itinerary)
                    sites = [urban[0], left[0], urban[len(urban) // 2], left[1]]
            for seeds in split.values():
                for seed in seeds:
                    for i, site in enumerate(sites[:site_count]):
                        if limit is not None and limit <= 0:
                            return
                        # Approach the stop control instead of spawning with the nose across its bar.
                        episode(
                            page,
                            out,
                            seed,
                            i,
                            max(
                                0,
                                site
                                - (
                                    48
                                    if curriculum == "left-turns"
                                    else 38
                                    if i % 2 == 0
                                    else 22
                                ),
                            ),
                            max_cases,
                            seconds,
                            curriculum,
                            native,
                            identity,
                        )
                        if limit is not None:
                            limit -= 1
        finally:
            br.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--max-cases", type=int, default=4)
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--sites", type=int, default=7)
    p.add_argument("--curriculum", choices=("mixed", "left-turns"), default="mixed")
    p.add_argument(
        "--native-checkpoint",
        type=Path,
        help="Use this D1 checkpoint for the source drive and every subsequent choice in both arms",
    )
    a = p.parse_args()
    run(
        a.url,
        a.output,
        a.limit,
        a.max_cases,
        a.seconds,
        a.sites,
        a.curriculum,
        a.native_checkpoint,
    )
