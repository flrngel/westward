"""Measure actual returns for the alternative lanes in a camera-only D1 decision."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import cv2
from collect_commitment_returns import drive, observe
from collect_fresh_choices import CollectionPolicy
from playwright.sync_api import sync_playwright

from drivers.local_vision.memory_pressure import footprint, require_headroom

SEEDS = (112019, 114013, 116009, 118033, 120011, 122021, 124067, 126011)


class KeepLane:
    """Hold lane while replaying an external action history. Never selects from labels."""

    image = None

    def system_one(self, state, query, media):
        self.image = media[0]
        ps = state["feasiblePaths"]
        straight = [
            n
            for n in ps
            if n not in ("abort_change", "back_off") and not n.startswith("change_")
        ]
        choice = max(straight or list(ps), key=lambda n: ps[n]["inThreeSecondsM"][1])
        return {
            "answers": {
                "maneuver": {
                    "choice": choice,
                    "probabilities": {n: float(n == choice) for n in ps},
                }
            }
        }


def run_clip(page, raw, dst, continuation_seconds, three_minute=False):
    seed, idx = raw["seed"], raw["case"]
    if seed not in SEEDS:
        raise ValueError("Unregistered physical traffic seed")
    dst.mkdir(parents=True, exist_ok=True)
    receipt = dst / "receipt.json"
    if receipt.is_file():
        if bool(json.loads(receipt.read_text()).get("threeMinute")) != three_minute:
            raise ValueError("Different lane outcome horizon in this destination")
        return
    plan = page.evaluate(
        "s=>rec.resetTrial(s)", {"seed": seed, "station": raw["originStation"]}
    )
    p = CollectionPolicy(plan, random.Random(seed + idx))
    p.decision_input_schema = "road"
    p.model = KeepLane()
    p.planner.compare_visible_lanes = True
    seen = {}
    stats = Counter()
    fingerprint = hashlib.sha256()
    last_od = 0.0
    final_tick = len(raw["command"]) + continuation_seconds * 5
    for t in range(final_tick + 1):
        if t % 25 == 0:
            require_headroom()
            if footprint(os.getpid()) >= 4 * 1024**3:
                raise MemoryError("Lane collector exceeded its cap")
        rgb, bus = observe(page)
        if len(bus) != (1 if t == 0 else 12):
            raise ValueError("Missing wheel and IMU samples")
        fingerprint.update(rgb)
        p.model.image = None
        command, _, _, row = p.decide(rgb, bus)
        opts = row["modelInput"]["feasiblePaths"]
        candidates = [
            n
            for n, v in opts.items()
            if n in ("change_left", "change_right") and "observedTraffic" in v
        ]
        stats["frames"] += 1
        stats["offered"] += bool(candidates)
        ready = (
            candidates
            and p.model.image is not None
            and t >= 2
            and stats["cases"] < 4
            and all(
                n not in seen or (t - seen[n][0] >= 22 and last_od - seen[n][1] >= 15)
                for n in candidates
            )
        )
        if ready:
            before = page.evaluate("rec.trialState()")
            nav = row["observation"]["routeEstimate"]
            alternatives = {}
            lasting = {}
            for name in candidates:
                side = 1 if name == "change_right" else -1
                call = [side, nav["stationM"]]
                forward = page.evaluate("v=>rec.compareLane(...v)", call)
                backward = page.evaluate("v=>rec.compareLane(...v,true)", call)
                if (
                    forward != backward
                    or before != page.evaluate("rec.trialState()")
                    or forward["frame"] != t * 12
                ):
                    raise ValueError(
                        "Counterfactual ordering changed the physical outcome"
                    )
                if (
                    alternatives
                    and next(iter(alternatives.values()))["keep"] != forward["keep"]
                ):
                    raise ValueError(
                        "Changing the alternative altered the keep-lane branch"
                    )
                if three_minute:
                    onward = page.evaluate("v=>rec.compareLane(...v,false,180)", call)
                    again = page.evaluate("v=>rec.compareLane(...v,true,180)", call)
                    if (
                        onward != again
                        or before != page.evaluate("rec.trialState()")
                        or onward["frame"] != 12 * t
                    ):
                        raise ValueError(
                            "The three-minute branches did not restore the camera source state"
                        )
                    lasting[name] = onward
                alternatives[name] = forward
                seen[name] = (t, last_od)
            case = dst / f"{t * 12:05}"
            case.mkdir(exist_ok=True)
            im = p.model.image
            if hashlib.sha256(im.tobytes()).hexdigest() != row["modelViewSHA256"]:
                raise ValueError("Different native montage")
            im.save(case / "choice.png")
            sample = {
                "input": {
                    "seed": seed,
                    "section": idx,
                    "frame": 12 * t,
                    "menu": list(opts),
                    "state": row["modelInput"],
                    "query": row["modelQuery"],
                    "image": str((case / "choice.png").relative_to(dst.parent)),
                    "pixels": row["modelViewSHA256"],
                },
                "audit": {
                    "source": "eight cameras and onboard wheel/IMU plus navigation",
                    "camera": hashlib.sha256(rgb).hexdigest(),
                    "sourceOdometerM": last_od,
                    "afterRecordedPrefix": t > len(raw["command"]),
                    "operatorOnlyReturns": alternatives,
                    "bothOrdersIdentical": True,
                },
            }
            (case / "case.json").write_text(json.dumps(sample))
            if three_minute:
                long_receipt = {
                    "matched": True,
                    "seed": seed,
                    "section": idx,
                    "frame": 12 * t,
                    "pixels": sample["input"]["pixels"],
                    "camera": sample["audit"]["camera"],
                    "horizonSeconds": 180,
                    "arms": lasting,
                }
                (case / "long.json").write_text(json.dumps(long_receipt) + "\n")
            stats["cases"] += 1
        if t >= len(raw["command"]) and stats["cases"] >= 4:
            break
        if t < final_tick:
            applied = raw["command"][t] if t < len(raw["command"]) else command
            status = drive(page, applied)
            last_od = status["odometerM"]
            if any(status["incidents"]):
                stats["prefixEndedAtIncident"] = 1
                break
    receipt.write_text(
        json.dumps(
            {
                "seed": seed,
                "site": idx,
                "actualCameraSHA256": fingerprint.hexdigest(),
                "threeMinute": three_minute,
                "stats": stats,
            }
        )
    )
    print(seed, idx, dict(stats), flush=True)


def run(url, source, out, continuation_seconds, three_minute=False):
    if not 0 <= continuation_seconds <= 60:
        raise ValueError("Expected a continuation between zero and sixty seconds")
    cv2.setNumThreads(1)
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = b.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/lane-decisions",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/lane-decisions")
            pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})}""",
                SEEDS[0],
            )
            for f in sorted(
                source.glob("*.json"),
                key=lambda p: tuple(reversed(list(map(int, p.stem.split("-"))))),
            ):
                run_clip(
                    pg,
                    json.loads(f.read_text()),
                    out / f.stem,
                    continuation_seconds,
                    three_minute,
                )
        finally:
            b.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--continuation-seconds", type=int, default=0)
    p.add_argument(
        "--three-minute",
        action="store_true",
        help="Measure both futures immediately at the live camera source, including post-prefix decisions.",
    )
    run(**vars(p.parse_args()))
