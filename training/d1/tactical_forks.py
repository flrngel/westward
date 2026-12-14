"""Compare a native maneuver with one feasible alternative from the same live observation."""

import argparse
import base64
import gc
import hashlib
import json
from pathlib import Path

import cv2
import mlx.core as mx
from branch_decisions import (
    REVISION,
    SensorHarness,
    SensorPolicy,
    check_memory,
    digest,
    fork_policy,
    rollout,
    view,
)
from decision_dataset import clean, dump
from focused_decisions import split_for
from playwright.sync_api import sync_playwright


def collect_one(page, template, root, job, dst):
    if job["seed"] not in (8421, 17389, 29443):
        raise ValueError("Unsupported collection seed")
    span = 85 if job["kind"] == "lane" else 90
    loc = max(0.0, job["station"] - span)
    settings = {"seed": job["seed"], "station": loc}
    itinerary = page.evaluate("o=>rec.resetTrial(o)", settings)
    policy = fork_policy(template)
    policy.harness = SensorHarness(itinerary)
    baseline = json.loads((root / str(job["seed"]) / "sections.json").read_text())[
        "routeLengthM"
    ]

    def observe():
        packet = page.evaluate("rec.observe()")
        return base64.b64decode(packet["jpeg"]), packet["samples"]

    prior = None
    commands = []
    for j in range(125):
        check_memory()
        first = observe()
        candidate = fork_policy(policy)
        cmd, _, _, detail = candidate.decide(*first)
        ans = detail["answers"]
        d = detail["decisionInterval"]
        chosen = d["maneuver"]
        paths = detail["modelInput"]["feasiblePaths"]
        frame = j * 12
        alt = None
        if (
            ans
            and d["authority"] == "model"
            and j >= 5
            and prior
            and split_for(job["seed"], baseline - prior["remainingM"]) == job["split"]
        ):
            if job["kind"] == "lane":
                alt = (
                    next((k for k in paths if k.startswith("change_")), None)
                    if not chosen.startswith("change_")
                    else next(
                        (
                            k
                            for k in paths
                            if k in ("proceed", "approach_stop", "slow_for_traffic")
                        ),
                        None,
                    )
                )
            elif (
                "slow_for_traffic" in paths
                and paths["slow_for_traffic"]["targetMph"] >= 3.5
            ):
                alt = (
                    "slow_for_traffic"
                    if chosen != "slow_for_traffic"
                    else ("creep" if "creep" in paths else "yield")
                )
        if alt and alt != chosen:
            del candidate
            initial = page.evaluate("rec.trialState()")
            sha = hashlib.sha256(first[0]).hexdigest()
            horizon = 60 if job["kind"] == "lane" else 35
            before, base = rollout(
                page, fork_policy(policy), first, prior, frame, None, controls=horizon
            )
            page.evaluate("o=>rec.resetTrial(o)", settings)
            for i in range(0, len(commands), 100):
                page.evaluate("rs=>rec.replay(rs)", commands[i : i + 100])
            other = observe()
            if other[1] != first[1] or digest(
                page.evaluate("rec.trialState()")
            ) != digest(initial):
                raise ValueError("Traffic or instruments changed across the fork")
            # Wheel/indicator animation history is renderer-local. Both first
            # decisions consume the actual captured exposure from the common
            # physical prefix; subsequent cameras are newly rendered.
            rendered = hashlib.sha256(other[0]).hexdigest()
            other = first
            after, changed = rollout(
                page, fork_policy(policy), other, prior, frame, alt, controls=horizon
            )
            keys = ("modelInput", "modelQuery", "modelViewSHA256", "answers")
            if any(
                digest(before[k]) != digest(after[k])
                or digest(before[k]) != digest(detail[k])
                for k in keys
            ):
                raise ValueError("D1 inputs or prediction changed across trials")
            image = view(
                dict(before, inputSHA256=sha, observationFrame=frame), first[0]
            )
            station = baseline - prior["remainingM"]
            episode = f"fresh/{job['seed']}/{round(loc)}"
            solution = {
                "job": {**job, "episode": episode},
                "frame": frame,
                "seed": job["seed"],
                "revision": REVISION,
                "split": job["split"],
                "stationM": station,
                "sectionStartM": loc,
                "simulatorVersion": json.loads(Path("package.json").read_text())[
                    "version"
                ],
                "startSHA256": digest(initial),
                "prefixSHA256": digest(commands),
                "rawCameraSHA256": sha,
                "rerenderedCameraSHA256": rendered,
                "decision": {k: before[k] for k in keys},
                "trials": [base, changed],
            }
            dst.mkdir(parents=True)
            (dst / "input.png").write_bytes(image)
            dump(dst / "comparison.json", solution)
            print(
                "PAIRED",
                job["kind"],
                job["split"],
                job["seed"],
                round(station),
                [
                    (
                        q["action"],
                        round(q["outcome"]["routeProgressM"], 2),
                        clean(q["outcome"]),
                    )
                    for q in solution["trials"]
                ],
                flush=True,
            )
            return
        policy = candidate
        state = page.evaluate("c=>rec.trialStep(c)", cmd)["info"]
        commands.append(
            {
                "start": frame,
                "end": state["frame"],
                "command": cmd,
                "odometerM": state["odometerM"],
                "speedMph": state["speedMph"],
                "episodeId": state["episodeId"],
                "collisions": state["collisions"],
                "peopleHit": state["contacts"]["peopleHit"],
            }
        )
        prior = state
        if state["disabled"] or state["atGoal"] or state["collisions"]:
            break
    raise ValueError("No eligible paired maneuver in the section")


def collect(url, root, schedule, out):
    cv2.setNumThreads(2)
    out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/model-film",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            page.goto(url.rstrip("/") + "/model-film")
            init = page.evaluate(
                """async()=>{let {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trafficDensity:'moderate'});return rec.itinerary}"""
            )
            model = SensorPolicy(init)
            for job in json.loads(schedule.read_text()):
                dest = out / digest(job)[:16]
                if (dest / "comparison.json").exists():
                    previous = json.loads((dest / "comparison.json").read_text())
                    if (
                        previous["revision"] != REVISION
                        or previous["simulatorVersion"]
                        != json.loads(Path("package.json").read_text())["version"]
                        or any(
                            previous["job"].get(k) != v
                            for k, v in job.items()
                            if k != "episode"
                        )
                    ):
                        raise ValueError("Stale comparison in output directory")
                    continue
                try:
                    check_memory()
                    collect_one(page, model, root, job, dest)
                except ValueError as e:
                    print("EXCLUDED", job["seed"], job["frame"], str(e), flush=True)
                gc.collect()
                mx.clear_cache()
        finally:
            browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("url")
    for k in ("root", "schedule", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    collect(**vars(a))
