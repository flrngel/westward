"""Rebuild verified photographic teacher decisions and inspect an additional swept following option."""

import argparse, hashlib, json, os, random
from collections import Counter
from pathlib import Path
import cv2
from playwright.sync_api import sync_playwright
from collect_commitment_returns import copy_driver, drive, observe
from collect_fresh_choices import CollectionPolicy
from collect_recorded_maneuvers import PreviousControl, equal_bus, synchronize
from demonstrated_lanes import coverage
from demonstration_seeds import SEEDS
from motion_preferences import source_windows
from drivers.local_vision.visible_lead_forecast import FILE, LeadClearance, features
from drivers.local_vision.direct_policy import maneuver_command
from drivers.local_vision.memory_pressure import footprint, require_headroom
from control_preferences import force
from teacher_queue_returns import sha


def collect(corpus, checkpoint, out, seed, seconds, url):
    if seed not in SEEDS:
        raise ValueError("Independent traffic only")
    folder = corpus / f"camera-{seed}"
    tape = corpus / f"{seed}-source.jsonl"
    h = json.loads((folder / "summary.json").read_text())
    receipt = json.loads((corpus / f"{seed}-browser-receipt.json").read_text())
    if not (
        receipt["reachedGoal"]
        and not receipt["incident"]
        and receipt["sourceTapeSHA256"] == h["sourceTapeSHA256"] == sha(tape)
        and h["teacherOnly"]
        and h["goalSeedExcluded"]
    ):
        raise ValueError("Wrong demonstration")
    calib = LeadClearance(checkpoint / FILE)
    max_ticks = min(
        h["stats"]["ticks"], seconds * 5 if seconds else h["stats"]["ticks"]
    )
    mask, schedule = coverage(tape, h["stats"]["ticks"], focused=True)
    if schedule["tickMaskSHA256"] != h["coverage"]["tickMaskSHA256"]:
        raise ValueError("Changed camera schedule")
    want = {}
    for l in (folder / "envelope.jsonl").open():
        r = json.loads(l)
        if r["frame"] < max_ticks * 12 and calib.forecast(features(r["state"])):
            want[r["frame"]] = r
    dst = out / f"{seed}"
    dst.mkdir(exist_ok=True, parents=True)
    stats = Counter()
    cv2.setNumThreads(1)
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = b.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/following-study",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/following-study")
            ns = pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');
              window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});
              return rec.resetTrial({seed,station:0})}""",
                seed,
            )
            p = CollectionPolicy(ns, random.Random(seed))
            p.model = PreviousControl()
            p.decision_input_schema = "road"
            p.planner.compare_visible_lanes = True
            memory = (None, 0)
            with tape.open() as f, (dst / "measured.jsonl").open("w") as w:
                for k, (q, arc) in enumerate(source_windows(f)):
                    fr = k * 12
                    if k >= max_ticks or not want or fr > max(want):
                        break
                    if k % 50 == 0:
                        require_headroom()
                        if footprint(os.getpid()) > 4 * 1024**3:
                            raise MemoryError("Camera comparison exceeded its cap")
                    if mask[k]:
                        raw, bus = observe(pg)
                        if not equal_bus(bus, q["bus"]):
                            raise ValueError("Changed wheels")
                        pre = copy_driver(p) if fr in want else None
                        _, _, _, base = p.decide(raw, bus)
                        if pre is not None:
                            archived = want[fr]
                            if (
                                hashlib.sha256(raw).hexdigest()
                                != archived["cameraSHA256"]
                                or base["modelInput"] != archived["state"]
                            ):
                                raise ValueError(
                                    f"Unmatched independent onboard exposure at {fr}"
                                )
                            pre.following_calibration = calib
                            pre.model.image = None
                            _, _, _, row = pre.decide(raw, bus)
                            stats["identical source"] += 1
                            oms = base["modelInput"]["feasiblePaths"]
                            opts = row["modelInput"]["feasiblePaths"]
                            if "follow" not in oms and "follow" in opts:
                                if set(opts) != set(oms) | {"follow"} or not all(
                                    opts[n] == z for n, z in oms.items()
                                ):
                                    raise ValueError("Incumbent trajectories changed")
                                im = pre.model.image
                                pix = row["modelViewSHA256"]
                                if (
                                    im is None
                                    or hashlib.sha256(im.tobytes()).hexdigest() != pix
                                ):
                                    raise ValueError("Different D1 photograph")
                                obs = row["observation"]
                                sc = row["roadScene"]
                                v = obs["vehicle"]
                                target = force(q["command"], v["wheelSpeedMps"])
                                values = {}
                                for name in ("proceed", "follow"):
                                    plan = next(
                                        g
                                        for g in sc["plans"]
                                        if g["allowed"] and g["name"] == name
                                    )
                                    cmd = maneuver_command(
                                        name,
                                        plan,
                                        v,
                                        obs["vision"],
                                        obs["routeEstimate"],
                                        sc,
                                        obs["surround"]["cornerHazard"],
                                    )
                                    values[name] = {
                                        "control": cmd,
                                        "forceError": abs(
                                            force(cmd, v["wheelSpeedMps"]) - target
                                        ),
                                        "endpointError": abs(
                                            plan["timed"][-1][2] - arc[-1][1]
                                        ),
                                    }
                                path = dst / f"{fr}.png"
                                im.save(path)
                                study = {
                                    "input": {
                                        "seed": seed,
                                        "section": k // 450,
                                        "frame": fr,
                                        "image": str(path.relative_to(out)),
                                        "menu": list(opts),
                                        "pixels": pix,
                                        "state": row["modelInput"],
                                        "query": row["modelQuery"],
                                    },
                                    "audit": {
                                        "camera": archived["cameraSHA256"],
                                        "sourceTape": receipt["sourceTapeSHA256"],
                                    },
                                    "measured": values,
                                }
                                w.write(json.dumps(study) + "\n")
                                w.flush()
                                stats["extra choice"] += 1
                            else:
                                stats["no new choice"] += 1
                        memory = synchronize(p, base, q["command"], memory)
                    else:
                        bus = pg.evaluate("rec.takeTrainingInstruments()")
                        if not equal_bus(bus, q["bus"]):
                            raise ValueError("Changed skipped wheels")
                        for t in bus:
                            p.harness.route.integrate(t)
                            p.harness.time += 1 / 60
                        p.harness.route.observe(bus[-1]["wheelSpeedMps"])
                        if k + 1 < len(mask) and mask[k + 1]:
                            p.intent.active = {}
                            p.recent_context = []
                            memory = None, 0
                    p.model.indicator = q["command"].get("indicator", "off")
                    post = drive(pg, q["command"])
                    if any(post["incidents"]):
                        raise ValueError("Incident on original replay")
        finally:
            b.close()
    if stats["identical source"] != len(want):
        raise ValueError("Missing target exposures")
    (dst / "complete.json").write_text(
        json.dumps(
            {
                "seconds": max_ticks / 5,
                "stats": stats,
                "candidates": len(want),
                "source": receipt["sourceTapeSHA256"],
                "calibration": sha(checkpoint / FILE),
            }
        )
    )
    print(seed, dict(stats), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "checkpoint", "out"):
        a.add_argument(k, type=Path)
    a.add_argument("--seed", type=int, required=True, choices=SEEDS)
    a.add_argument("--seconds", type=int)
    a.add_argument("--url", required=True)
    collect(**vars(a.parse_args()))
