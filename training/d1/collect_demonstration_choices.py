"""Measure which recorded traffic-search actions the camera-only native D1 menu can express."""

import argparse
import hashlib
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

import cv2
from collect_commitment_returns import drive, observe
from collect_fresh_choices import CollectionPolicy
from playwright.sync_api import sync_playwright

from drivers.local_vision.memory_pressure import footprint, require_headroom

cv2.setNumThreads(1)


class Label:
    def __init__(self):
        self.pos = [0, 0]
        self.image = None

    def system_one(self, s, q, media):
        self.image = media[0]
        ds = compare(self.pos, s["feasiblePaths"])
        sel = ds[0][1]
        return {
            "answers": {
                "maneuver": {
                    "choice": sel,
                    "probabilities": {n: float(n == sel) for n in s["feasiblePaths"]},
                }
            }
        }


def compare(f, opts):
    return sorted(
        (
            math.hypot(
                1.9 * (p["inThreeSecondsM"][0] - f[0]), p["inThreeSecondsM"][1] - f[1]
            ),
            n,
        )
        for n, p in opts.items()
    )


def run(url, d, seed, max_ticks):
    dst = d / f"camera-{seed}"
    dst.mkdir(exist_ok=True)
    tp = d / f"{seed}-source.jsonl"
    stats = Counter()
    lastsave = -50
    if seed == 61583:
        raise ValueError("Training seed required")
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = br.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/demonstration-replay",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            page.goto(url.rstrip("/") + "/demonstration-replay")
            it = page.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});return rec.resetTrial({seed,station:0})}""",
                seed,
            )
            samp = CollectionPolicy(it, random.Random(seed))
            samp.decision_input_schema = "road"
            samp.model = label = Label()
            with (
                tp.open() as ff,
                (dst / "labels.jsonl").open("w") as out,
                (dst / "coverage.jsonl").open("w") as cover,
            ):
                for k, l in enumerate(ff):
                    if k >= max_ticks:
                        break
                    if k % 40 == 0:
                        require_headroom()
                        if footprint(os.getpid()) > 4 * 1024**3:
                            raise MemoryError(
                                "Camera label extraction exceeded four GiB"
                            )
                    row = json.loads(l)
                    rgb, bus = observe(page)
                    expected = row["bus"]
                    if len(bus) != len(expected) or any(
                        set(a) != set(b)
                        or any(
                            abs(v - b[z]) > 2e-7
                            if isinstance(v, (int, float))
                            else v != b[z]
                            for z, v in a.items()
                        )
                        for a, b in zip(bus, expected)
                    ):
                        raise ValueError(
                            f"Instrument tape diverged at {k}: {bus[:1]} vs {expected[:1]}"
                        )
                    if row["source"] is not None:
                        state = page.evaluate("rec.trialState()")
                        actors = state["traffic"]["actors"]
                        truth = row["source"]
                        if (
                            abs(state["remainingM"] - row["remaining"]) > 0.001
                            or len(actors) != len(truth)
                            or any(
                                (a["actorId"], a["kind"]) != (b["actorId"], b["kind"])
                                or math.dist(a["center"], b["center"]) > 2e-6
                                for a, b in zip(actors, truth)
                            )
                        ):
                            raise ValueError(f"World witness diverged at {k}")
                    label.pos = row["evaluator"]["future3"][:2]
                    label.image = None
                    proposal, _, _, r = samp.decide(rgb, bus)
                    s = r["modelInput"]
                    di = r["decisionInterval"]
                    ds = compare(label.pos, s["feasiblePaths"])
                    err, choice = ds[0]
                    lead = label.pos[1]
                    tol = max(1.2, 0.17 * max(0, lead))
                    if k % 5 == 0:
                        vw = r["observation"]["vision"]
                        sc = r["roadScene"]
                        fit = s["feasiblePaths"][choice]
                        cover.write(
                            json.dumps(
                                {
                                    "frame": row["frame"],
                                    "station": row["odo"],
                                    "proposedCommand": proposal,
                                    "appliedCommand": row["command"],
                                    "actual3": label.pos,
                                    "actual1": row["evaluator"]["future1"],
                                    "bestName": choice,
                                    "proposed3": fit["inThreeSecondsM"],
                                    "bestError": err,
                                    "tol": tol,
                                    "authority": di["authority"],
                                    "vehicles": s["nearbyRoadUsers"],
                                    "navigation": s["navigation"],
                                    "visionGap": vw["frontGapM"],
                                    "closing": vw["closingMps"],
                                    "measuredVehicle": r["observation"]["vehicle"],
                                    "rawActors": sc["actors"],
                                    "rangeSources": vw["rangeSources"],
                                    "rule": sc["rule"],
                                    "signal": sc["signal"]["aspect"],
                                    "stop": sc["stopPositionM"],
                                    "paths": [
                                        {
                                            k: p.get(k)
                                            for k in (
                                                "name",
                                                "feasible",
                                                "reason",
                                                "targetMps",
                                                "conflict",
                                                "timed",
                                            )
                                        }
                                        for p in sc["plans"]
                                    ],
                                }
                            )
                            + "\n"
                        )
                    stats["ticks"] += 1
                    stats["fast teacher"] += int(lead >= 6)
                    stats["fast teacher, no close option"] += int(
                        lead >= 6 and err > tol
                    )
                    stats["fast teacher, only yield"] += int(
                        lead >= 6 and list(s["feasiblePaths"]) == ["yield"]
                    )
                    clean = (
                        label.image is not None
                        and len(ds) >= 2
                        and err <= tol
                        and ds[1][0] - err >= max(0.85, 0.12 * lead)
                        and k - lastsave >= 5
                    )
                    if clean:
                        pp = dst / f"{row['frame']:07}.png"
                        label.image.save(pp)
                        if (
                            hashlib.sha256(label.image.tobytes()).hexdigest()
                            != r["modelViewSHA256"]
                        ):
                            raise ValueError("Wrong model montage")
                        out.write(
                            json.dumps(
                                {
                                    "input": {
                                        "seed": seed,
                                        "section": 0,
                                        "frame": row["frame"],
                                        "menu": list(s["feasiblePaths"]),
                                        "state": s,
                                        "query": r["modelQuery"],
                                        "image": str(pp.relative_to(d)),
                                        "pixels": r["modelViewSHA256"],
                                    },
                                    "target": {
                                        "label": choice,
                                        "teacherEndpoint": label.pos,
                                        "endpointErrorM": err,
                                        "secondErrorM": ds[1][0],
                                    },
                                    "audit": {
                                        "camera": hashlib.sha256(rgb).hexdigest(),
                                        "actualPedals": row["command"],
                                        "odom": row["odo"],
                                    },
                                }
                            )
                            + "\n"
                        )
                        lastsave = k
                        stats["label " + choice] += 1
                    actual = drive(page, row["command"])
                    if any(actual["incidents"]):
                        raise ValueError(f"Tape incident at {k} {actual}")
                    if (k + 1) % 100 == 0:
                        out.flush()
                        print(k + 1, dict(stats), flush=True)
            (dst / "summary.json").write_text(
                json.dumps(
                    {
                        "stats": stats,
                        "sourceTapeSHA256": hashlib.sha256(tp.read_bytes()).hexdigest(),
                        "seed": seed,
                        "cameraOnlyInputs": True,
                        "teacherOnly": True,
                    },
                    indent=2,
                )
            )
        finally:
            br.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--ticks", type=int, default=3000)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    run(a.url, a.directory, a.seed, a.ticks)
