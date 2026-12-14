"""Test a frozen braking residual on independent camera panels before any road trial.

Run the score subcommand with the camera tree. Run the measure subcommand
against the dedicated training server, adding its training/d1 to PYTHONPATH.
The instructor commands only restore the independent traffic origin.
"""

import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from check_focus import frozen_model
from fit_coasting import adjust, arm_valid, inputs
from PIL import Image
from playwright.sync_api import sync_playwright

from drivers.local_vision.direct_policy import track_control
from drivers.local_vision.maneuver_head import attach
from drivers.local_vision.memory_pressure import require_headroom


def score(cameras, report, parent, out):
    d = out
    d.mkdir(exist_ok=True, parents=True)
    config = json.loads(report.read_text())["selected"]
    model = attach(frozen_model(), parent)
    w = np.array(config["b"]), config["cut"]
    out = {}
    for seed in (8421, 152003, 29443):
        src = cameras / str(seed)
        dest = d / f"{seed}.jsonl"
        count = 0
        diff = 0
        with gzip.open(src / "camera-choices.jsonl.gz") as f, dest.open("w") as sink:
            for line in f:
                if b'"slow_for_traffic"' not in line:
                    continue
                q = json.loads(line)
                s = q["state"]
                ftr = inputs(s, {"slow_for_traffic": 0.5, "yield": 0.5})
                if not ftr or q["seed"] != seed:
                    continue
                x, _z = ftr
                if x @ w[0] <= w[1] or not q["query"] or not s["temporal"]["trigger"]:
                    continue
                require_headroom()
                with Image.open(src / q["image"]) as im:
                    img = im.convert("RGB")
                if hashlib.sha256(img.tobytes()).hexdigest() != q["pixels"]:
                    raise ValueError("Changed exposure")
                ans = model.system_one(s, q["query"], media=[img])["answers"]["maneuver"]
                prior = ans["probabilities"]
                new = adjust(s, prior, w)
                sink.write(
                    json.dumps(
                        {
                            "seed": seed,
                            "frame": q["frame"],
                            "image": q["image"],
                            "prior": prior,
                            "new": new,
                            "choice": ans["choice"],
                            "pixels": q["pixels"],
                        }
                    )
                    + "\n"
                )
                count += 1
                diff += int(new is not None)
        out[seed] = {"eligible": count, "changed": diff}
        print(seed, count, diff, flush=True)
    (d / "coverage.json").write_text(json.dumps(out, indent=2))


def measure(cameras, source, out, url):
    from collect_continuous_traffic import RUN

    r = out
    run = RUN.replace("items=>{", "async items=>{").replace(
        "const {info:i}=rec.trialStep(q.command);",
        "if(q.job) p.label=await rec.measureNativeOptionClock(q.job); const {info:i}=rec.trialStep(q.command);",
    )
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = b.new_page()
            pg.set_default_timeout(120000)
            pg.route(
                "**/brake-choice", lambda z: z.fulfill(content_type="text/html", body="<canvas></canvas>")
            )
            pg.goto(url.rstrip("/") + "/brake-choice")
            for seed in (8421, 152003, 29443):
                jobs = {}
                results = []
                diffs = {x["frame"]: x for x in map(json.loads, (r / f"{seed}.jsonl").open()) if x["new"]}
                if not diffs:
                    continue
                raw = source / f"{seed}-source.jsonl"
                d = cameras / str(seed)
                card = json.load((d / "complete.json").open())
                rc = json.load((source / f"{seed}-browser-receipt.json").open())
                with raw.open("rb") as f:
                    assert (
                        card["source"]
                        == rc["sourceTapeSHA256"]
                        == hashlib.file_digest(f, "sha256").hexdigest()
                        and rc["reachedGoal"]
                        and not rc["incident"]
                    )
                with gzip.open(d / "camera-choices.jsonl.gz") as g:
                    for l in g:
                        q = json.loads(l)
                        fr = q["frame"]
                        if fr not in diffs:
                            continue
                        assert q["pixels"] == diffs[fr]["pixels"]
                        s = q["scene"]
                        obs = q["observation"]
                        a = {p["name"]: p for p in s["plans"] if p["allowed"]}
                        p = a["slow_for_traffic"]
                        jobs[fr] = {
                            "source": "camera-exposure",
                            "seed": seed,
                            "frame": fr,
                            "station": obs["routeEstimate"]["stationM"],
                            "terminalTicks": 26,
                            "stop": p.get("stopBeforeM", s["stopPositionM"]),
                            "preview": p["path"],
                            "target": p["targetMps"],
                            "commands": {
                                "move": track_control("slow_for_traffic", p, obs, s),
                                "hold": track_control("yield", a["yield"], obs, s),
                            },
                        }
                assert set(jobs) == set(diffs)
                pg.evaluate(
                    """async seed=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});window.odo=0;rec.resetTrial({seed,station:0})}""",
                    seed,
                )
                with raw.open() as f:
                    while lines := list(itertools.islice(f, 48)):
                        items = [json.loads(l) for l in lines]
                        for item in items:
                            if item["frame"] in jobs:
                                item["job"] = jobs[item["frame"]]
                        answer = pg.evaluate(run, items)
                        if answer["error"]:
                            raise ValueError(answer["error"])
                        for row in answer["rows"]:
                            if "label" not in row:
                                continue
                            a = row["label"]
                            outcome = {"seed": seed, "frame": row["frame"], "target": a, "valid": False}
                            if not a.get("excluded") and a["repeated"]:
                                h, m = a["hold"], a["move"]
                                markers = [
                                    (48.2 if x is None else x) - (48.2 if y is None else y)
                                    for x, y in zip(h["times"], m["times"])
                                    if x is not None or y is not None
                                ]
                                if markers and arm_valid(m) and arm_valid(h):
                                    outcome.update(
                                        valid=True, gainS=round(sum(markers[-2:]) / len(markers[-2:]), 3)
                                    )
                            results.append(outcome)
                            print(seed, row["frame"], outcome["valid"], outcome.get("gainS"), flush=True)
                        if len(results) == len(jobs):
                            break
                assert len(results) == len(jobs)
                (r / f"{seed}-paired.json").write_text(json.dumps(results, indent=2))
        finally:
            b.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for f, args in [
        (score, ["cameras", "report", "parent", "out"]),
        (measure, ["cameras", "source", "out", "url"]),
    ]:
        cmd = sub.add_parser(f.__name__)
        for name in args:
            cmd.add_argument(name, type=Path if name != "url" else str)
        cmd.set_defaults(action=f)
    options = vars(p.parse_args())
    options.pop("action")(**options)
