"""Measure checked alternatives at real, low-speed junction approaches across an independent commute."""

import argparse
import hashlib
import json
import os
import random
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import cv2
from playwright.sync_api import sync_playwright
from collect_commitment_returns import observe, drive
from collect_fresh_choices import CollectionPolicy
from collect_recorded_maneuvers import PreviousControl, equal_bus, synchronize
from demonstration_seeds import SEEDS
from drivers.local_vision.action_values import observed_green_queue
from drivers.local_vision.direct_policy import maneuver_command
from drivers.local_vision.memory_pressure import footprint, require_headroom
from teacher_queue_returns import add_decision, sha


def schedule(src, lights, n):
    """Sampling uses the recorded odometer, wheel speed, pedals and pre-trip navigation only."""
    blocks = {}
    for k, q in enumerate(src[:n]):
        i = bisect_left(lights, q["odo"] - 7)
        if i == len(lights) or lights[i] - q["odo"] > 65:
            continue
        b = q["bus"][-1]
        if not 0 <= b["wheelSpeedMps"] <= 5:
            continue
        blocks.setdefault(i, []).append(k)
    flags = bytearray(n)
    events = []
    for i, arr in sorted(blocks.items()):
        # One slow arrival, a sustained restart and a later slow exposure.
        # The resulting scene must still independently show a fresh green and a live queue.
        release = [
            k
            for k in arr
            if k >= 6
            and k + 5 < n
            and src[k - 6]["bus"][-1]["wheelSpeedMps"] < 0.65
            and src[k + 5]["bus"][-1]["wheelSpeedMps"] > 1.0
            and src[k]["command"]["throttle"] > 0.08
        ]
        selected = []
        for k in [*release[:1], arr[0], arr[-1], arr[len(arr) // 2]]:
            if all(abs(k - j) >= 28 for j in selected):
                selected.append(k)
                events.append((i, k))
                for j in range(max(0, k - 25), min(n, k + 22)):
                    flags[j] = 1
            if len(selected) >= 3:
                break
    return flags, events


SKIP = """rows=>{for(const r of rows){const b=rec.takeTrainingInstruments();
  if(b.length!==r.bus.length||b.some((x,i)=>Object.entries(x).some(([k,v])=>typeof v==='number'?Math.abs(v-r.bus[i][k])>2e-7:v!==r.bus[i][k])))throw Error('Changed skipped wheel history at '+r.frame);
  const {info:t}=rec.trialStep(r.command);if(t.frame!==r.frame+12||Math.abs(t.odometerM-r.after)>1e-6||t.collisions||t.contacts.contacts||t.disabled||t.motion!=='road'||t.signalCrossings.some(e=>e.aspect==='red'))throw Error('Changed physical history at '+r.frame)
}}"""


def run(corpus, out, url, seed):
    if seed not in SEEDS or seed == 61583:
        raise ValueError("Independent teacher seeds only")
    tape = corpus / f"{seed}-source.jsonl"
    receipt = json.loads((corpus / f"{seed}-browser-receipt.json").read_text())
    if not (
        receipt["seed"] == seed
        and receipt["reachedGoal"]
        and not receipt["incident"]
        and sha(tape) == receipt["sourceTapeSHA256"]
    ):
        raise ValueError("Require a verified complete demonstration")
    src = [json.loads(l) for l in tape.open()]
    n = min(len(src) - 9, 5 * receipt["seconds"])
    if n <= 0 or any(r["frame"] != k * 12 for k, r in enumerate(src)):
        raise ValueError("Incomplete demonstration")
    media = out / "media"
    original = out / "exposures"
    physical = out / "physical"
    folder = original / f"camera-{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    physical.mkdir(exist_ok=True, parents=True)
    jobs = {}
    stats = Counter()
    cv2.setNumThreads(1)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = browser.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/queue-approaches",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/queue-approaches")
            plan = pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');
             window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});
             return rec.resetTrial({seed,station:0})}""",
                seed,
            )
            mask, events = schedule(src, sorted(plan["lights"]), n)
            print(seed, len(events), sum(mask), flush=True)
            h = CollectionPolicy(plan, random.Random(seed))
            h.decision_input_schema = "road"
            h.model = PreviousControl()
            h.planner.compare_visible_lanes = True
            k = warm = 0
            memory = (None, 0)
            while k < n:
                if not mask[k]:
                    j = k
                    while j < n and not mask[j] and j - k < 128:
                        j += 1
                    batch = [
                        {
                            "frame": src[i]["frame"],
                            "bus": src[i]["bus"],
                            "command": src[i]["command"],
                            "after": src[i + 1]["odo"],
                        }
                        for i in range(k, j)
                    ]
                    pg.evaluate(SKIP, batch)
                    for q in src[k:j]:
                        for b in q["bus"]:
                            h.harness.route.integrate(b)
                            h.harness.time += 1 / 60
                        h.harness.route.observe(q["bus"][-1]["wheelSpeedMps"])
                        h.model.indicator = q["command"].get("indicator", "off")
                    warm = 0
                    h.intent.active = {}
                    h.recent_context = []
                    memory = None, 0
                    k = j
                    continue
                if k % 40 == 0:
                    require_headroom()
                    if footprint(os.getpid()) > 4 * 1024**3:
                        raise MemoryError("Exceeded the camera collector budget")
                q = src[k]
                fr = q["frame"]
                rgb, bus = observe(pg)
                if not equal_bus(bus, q["bus"]):
                    raise ValueError(f"Changed wheel history at {fr}")
                h.model.image = None
                cmd, _, _, r = h.decide(rgb, bus)
                warm += 1
                state = r["modelInput"]
                scene = r["roadScene"]
                v = r["observation"]
                actual = r["decisionInterval"]["maneuver"]
                if (
                    warm >= 21
                    and h.model.image is not None
                    and observed_green_queue(state)
                    and (not jobs or fr - max(jobs) >= 120)
                ):
                    opts = []
                    for p in scene["plans"]:
                        if not p["allowed"] or p["name"] not in state["feasiblePaths"]:
                            continue
                        c = maneuver_command(
                            p["name"],
                            p,
                            v["vehicle"],
                            v["vision"],
                            v["routeEstimate"],
                            scene,
                            v["surround"]["cornerHazard"],
                        )
                        if p["name"] == actual and c != cmd:
                            raise ValueError(
                                "Named trajectory differs from the executed control"
                            )
                        opts.append({**p, "control": c})
                    im = h.model.image
                    pixels = hashlib.sha256(im.tobytes()).hexdigest()
                    if pixels != r["modelViewSHA256"]:
                        raise ValueError("D1 decision montage changed")
                    path = folder / f"{fr}.png"
                    im.save(path)
                    record = {
                        "frame": fr,
                        "state": state,
                        "selected": actual,
                        "cameraSHA256": hashlib.sha256(rgb).hexdigest(),
                        "options": opts,
                        "decision": {
                            "query": r["modelQuery"],
                            "pixels": pixels,
                            "image": str(path.relative_to(original)),
                        },
                    }
                    add_decision(record, seed, src, mask, jobs, original, media)
                    if fr in jobs:
                        j = jobs[fr]
                        runs = pg.evaluate("v=>rec.measureTeacherWait(v)", j)
                        (physical / f"{seed}-{j['section']}-{fr}.json").write_text(
                            json.dumps(
                                {
                                    "job": j,
                                    "exposureSHA256": j["exposureSHA256"],
                                    "modelViewSHA256": pixels,
                                    "runs": runs,
                                }
                            )
                        )
                        stats["measured"] += 1
                    else:
                        path.unlink()
                memory = synchronize(h, r, q["command"], memory)
                h.model.indicator = q["command"].get("indicator", "off")
                post = drive(pg, q["command"])
                if (
                    any(post["incidents"])
                    or abs(post["odometerM"] - src[k + 1]["odo"]) > 1e-6
                ):
                    raise ValueError("Changed demonstration")
                stats["photos"] += 1
                k += 1
                if stats["photos"] % 300 == 0:
                    print(seed, k, dict(stats), flush=True)
        finally:
            browser.close()
    if stats["measured"] != len(jobs) or stats["photos"] != sum(mask):
        raise ValueError("Incomplete queue survey")
    (out / f"jobs-{seed}.json").write_text(json.dumps(list(jobs.values())))
    (out / f"verified-{seed}.json").write_text(
        json.dumps(
            {
                "jobs": len(jobs),
                "ticks": n,
                "source": sha(tape),
                "cameraSchedule": hashlib.sha256(mask).hexdigest(),
                "events": events,
                "stats": stats,
            }
        )
    )
    print(seed, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    run(**vars(p.parse_args()))
