"""Measure a checked reverse against holding or advancing from independent camera exposures."""

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import cv2
from collect_commitment_returns import copy_driver, drive, observe
from collect_fresh_choices import CollectionPolicy
from playwright.sync_api import Error as BrowserError, sync_playwright

from drivers.local_vision.memory_pressure import (
    FOOTPRINT_LIMIT,
    footprint,
    require_headroom,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/nike-commute"))
from collect_recorded_maneuvers import equal_bus
from drive_history import branch_from

SEEDS = {8421, 17389, 29443}


def bound():
    require_headroom()
    if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
        raise MemoryError("Recovery collection exceeded its memory limit")


class Checked:
    """Training intervention. Recheck the camera proposal before each short reverse command."""

    def __init__(self):
        self.want = None
        self.image = None

    def system_one(self, state, query, media):
        paths = state["feasiblePaths"]
        self.image = media[0]
        if self.want in paths:
            choice = self.want
        elif self.want == "back_off":
            choice = "yield"
        else:
            forward = [
                n
                for n in paths
                if n not in ("yield", "back_off") and paths[n]["inThreeSecondsM"][1] > 0
            ]
            choice = max(
                forward, key=lambda n: paths[n]["inThreeSecondsM"][1], default="yield"
            )
        return {
            "answers": {
                "maneuver": {
                    "choice": choice,
                    "probabilities": {n: float(n == choice) for n in paths},
                }
            }
        }


def run_arm(
    page, snapshot, policy, first, first_bus, initial, expected, action, seconds, prefix
):
    page.evaluate("id=>rec.restoreTrainingView(id)", snapshot)
    rgb, rest = observe(page)
    if rgb != first or rest or initial != page.evaluate("rec.trialState()"):
        raise ValueError("Changed starting exposure, instruments or actor geometry")
    p = copy_driver(policy)
    p.model = Checked()
    incidents = [0] * 6
    trace = []
    end = None
    retreat_ended = False
    for tick in range(seconds * 5):
        if tick % 40 == 0:
            bound()
        rgb, bus = (first, first_bus) if tick == 0 else observe(page)
        p.model.want = (
            (
                ("yield" if retreat_ended else "back_off")
                if action == "back_off"
                else action
            )
            if tick < prefix
            else None
        )
        cmd, _, _, row = p.decide(rgb, bus)
        di = row["decisionInterval"]
        if tick == 0 and (
            row["modelViewSHA256"] != expected or di["maneuver"] != action
        ):
            raise ValueError("Intervention changed the start or was not selected")
        if tick and di["maneuver"] != "back_off" and action == "back_off":
            retreat_ended = True
        if di["maneuver"] not in row["modelInput"]["feasiblePaths"]:
            raise ValueError("Infeasible branch command")
        end = drive(page, cmd)
        incidents = list(map(max, incidents, end["incidents"]))
        bus = row["modelInput"]["vehicle"]
        trace.append(
            {
                "t": tick / 5,
                "choice": di["maneuver"],
                "gear": bus["gear"],
                "speed": bus["wheelSpeedMps"],
                "throttle": cmd["throttle"],
                "brake": cmd["brake"],
                "remainingM": end["remainingM"],
                "frame": end["frame"],
                "paths": list(row["modelInput"]["feasiblePaths"]),
                "clearance": end["closestVehicle"],
            }
        )
        if any(incidents):
            break
    return {
        "action": action,
        "progressM": initial["remainingM"] - end["remainingM"],
        "incidents": incidents,
        "seconds": len(trace) / 5,
        "trace": trace,
    }


def fork(page, driver, rgb, bus, row, site, out, seconds):
    # The source observation has been consumed. Restore the whole renderer and instrument queue per arm.
    snapshot = page.evaluate("rec.saveTrainingView()")
    state = page.evaluate("rec.trialState()")
    try:
        base = row["modelInput"]
        actions = ["yield", "back_off"]
        alternatives = [
            n
            for n in base["feasiblePaths"]
            if n not in actions and base["feasiblePaths"][n]["inThreeSecondsM"][1] > 0
        ]
        if alternatives:
            actions.append(
                max(
                    alternatives,
                    key=lambda n: base["feasiblePaths"][n]["inThreeSecondsM"][1],
                )
            )
        arms = {}
        for name in actions:
            arms[name] = run_arm(
                page,
                snapshot,
                driver,
                rgb,
                bus,
                state,
                row["modelViewSHA256"],
                name,
                seconds,
                15,
            )
        # Re-run the first three seconds after all other arms to catch state leaking across restores.
        for name in reversed(actions):
            test = run_arm(
                page,
                snapshot,
                driver,
                rgb,
                bus,
                state,
                row["modelViewSHA256"],
                name,
                3,
                15,
            )
            if test["trace"] != arms[name]["trace"][:15]:
                raise ValueError("Order-dependent physical control")
        return {
            "site": site,
            "state": base,
            "query": row["modelQuery"],
            "frame": state["traffic"]["frame"],
            "firstCamera": hashlib.sha256(rgb).hexdigest(),
            "modelView": row["modelViewSHA256"],
            "arms": arms,
        }
    finally:
        page.evaluate("id=>rec.restoreTrainingView(id)", snapshot)
        page.evaluate("id=>rec.releaseTrainingView(id)", snapshot)


def site_run(page, corpus, site, output, seconds):
    src = corpus / site["source"]
    meta = json.loads((src / "drive.result.json").read_text())
    with (src / "drive.jsonl").open() as f:
        original = json.loads(next(f))["operator"]
    if original["trafficSeed"] != site["seed"] or site["seed"] not in SEEDS:
        raise ValueError("Unregistered source")
    plan = page.evaluate(
        "o=>rec.resetTrial(o)",
        {"station": meta.get("routeStartM", 0), "seed": site["seed"]},
    )
    policy = CollectionPolicy(plan, random.Random(site["seed"]))
    policy.model = Checked()
    policy.decision_input_schema = "road"
    start = max(0, site["frame"] - 600)
    branch_from(page, policy.harness, src / "drive.mp4", start, bound)
    for line in (src / "drive.jsonl").open():
        raw = json.loads(line)
        frame = raw["observationFrame"]
        if frame < start:
            continue
        if frame > site["endFrame"] + 120:
            break
        rgb, bus = observe(page)
        if not equal_bus(bus, raw["samples"]):
            raise ValueError("Physical source instruments diverged")
        # Compare the actual actors to their recorded pre-command ground truth only inside the evaluator.
        policy.model.want = raw["decisionInterval"]["maneuver"]
        original = copy_driver(policy) if frame >= site["frame"] else None
        _, _, _, row = policy.decide(rgb, bus)
        if (
            original
            and "back_off" in row["modelInput"]["feasiblePaths"]
            and row["decisionInterval"]["modelCalled"]
        ):
            # Match archived actor geometry before measuring differences. Render the new source live.
            with (src / "episodes/evaluator-traffic.jsonl").open() as data:
                recorded = next(
                    json.loads(v) for v in data if json.loads(v)["frame"] == frame
                )
            actual = page.evaluate("rec.trialState().traffic")
            # The source recording nominates a site, not a target. Both interventions
            # are measured from the same new browser snapshot even if the old
            # renderer had different traffic. Keep distinct source provenance.
            observed = {u["actorId"]: u for u in actual["actors"]}
            archived = {u["actorId"]: u for u in recorded["actors"]}
            common = set(observed) & set(archived)
            center_error = max(
                (
                    math.dist(observed[k]["center"], archived[k]["center"])
                    for k in common
                ),
                default=0,
            )
            heading_error = max(
                (abs(observed[k]["axisDeg"] - archived[k]["axisDeg"]) for k in common),
                default=0,
            )
            same = (
                set(observed) == set(archived)
                and center_error <= 1e-5
                and heading_error <= 1e-5
                and all(observed[k]["kind"] == archived[k]["kind"] for k in common)
            )
            result = fork(page, original, rgb, bus, row, site, output, seconds)
            result["sourceReplay"] = {
                "identicalHistoricalActors": same,
                "currentActorCount": len(observed),
                "historicalActorCount": len(archived),
                "commonIds": len(common),
                "maxCenterErrorM": center_error,
                "maxHeadingErrorDeg": heading_error,
                "pixelsMatchArchive": raw["inputSHA256"] == result["firstCamera"],
                "labelsFrom": "new paired camera-loop rollouts",
            }
            image = policy.model.image
            if hashlib.sha256(image.tobytes()).hexdigest() != result["modelView"]:
                raise ValueError("Wrong model tensor")
            image.save(output.with_suffix(".png"))
            return result
        drive(page, raw["command"])
    return {"site": site, "excluded": "no freshly confirmed checked reverse decision"}


def collect(url, corpus, sites, out, seconds, seed):
    if seed not in SEEDS or seconds < 5:
        raise ValueError("Choose an independent seed and physical horizon")
    cv2.setNumThreads(1)
    jobs = [q for q in json.loads(sites.read_text()) if q["seed"] == seed]
    out.mkdir(parents=True, exist_ok=True)
    density = json.loads(
        (corpus / jobs[0]["source"] / "drive.result.json").read_text()
    ).get("trafficDensity", "city")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/recovery-training",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            page.goto(url.rstrip("/") + "/recovery-training")
            page.evaluate(
                """async o=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({...o,modelDrive:true,trainingLaneTrials:true})}""",
                {"seed": seed, "trafficDensity": density},
            )
            for site in jobs:
                dst = out / f"{seed}-{site['section']}-{site['frame']}.json"
                if dst.exists():
                    continue
                try:
                    result = site_run(page, corpus, site, dst, seconds)
                except BrowserError as err:
                    # A different historical actor may change the route before this
                    # frame. Keep that missing exposure explicit, then reset the next site.
                    key = "Checkpoint replay diverged at frame "
                    if key not in str(err):
                        raise
                    frame = int(str(err).split(key, 1)[1].split()[0])
                    result = {
                        "site": site,
                        "excluded": "historical controls did not reproduce",
                        "firstDivergentFrame": frame,
                    }

                dst.write_text(json.dumps(result) + "\n")
                print(
                    dst.name,
                    result.get("excluded")
                    or {
                        k: (round(a["progressM"], 2), a["incidents"])
                        for k, a in result["arms"].items()
                    },
                    flush=True,
                )
        finally:
            browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus", "sites", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--seed", type=int, required=True)
    collect(**vars(p.parse_args()))
