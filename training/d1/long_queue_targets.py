"""Measure sustained release versus hold returns at real, camera-conditioned D1 choices."""

import argparse, gzip, hashlib, io, json, statistics
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
from camera_prehistory import CameraHistory, PAST_TICKS
from collect_commitment_returns import observe
from collect_recorded_maneuvers import equal_bus
from demonstration_seeds import SEEDS, splits
from drivers.local_vision.direct_policy import maneuver_command
from drivers.local_vision.sequence_preference import eligible
from paired_long_odometry import REPLAY

RENDERED_REPLAY = REPLAY.replace("[fr,c,odo]", "[fr,c,odo,photo]").replace(
    "rec.takeTrainingInstruments();",
    "if(photo){rec.observe();}else{rec.takeTrainingInstruments();}",
)
from teacher_queue_returns import sha
from measured_action_sequences import merge


def choices(q, y):
    s = q["state"]
    o = q["observation"]
    sc = q["scene"]
    v = o["vehicle"]["wheelSpeedMps"]
    ns = list(s["feasiblePaths"])
    if (
        not s["temporal"]["trigger"]
        or not eligible(ns)
        or q["changing"]
        or s["road"].get("merging")
        or o["vehicle"]["gear"] != "D"
        or not 0 <= v < 4
        or not y["arc"]
    ):
        return
    opts = {p["name"]: p for p in sc["plans"] if p["allowed"] and p["name"] in ns}
    if set(opts) != set(ns):
        raise ValueError("Changed legal menu")

    def command(p):
        return maneuver_command(
            p["name"],
            p,
            o["vehicle"],
            o["vision"],
            o["routeEstimate"],
            sc,
            o["surround"]["cornerHazard"],
        )

    hold = command(opts["yield"])
    moving = []
    for name, p in opts.items():
        if name == "yield":
            continue
        c = command(p)
        if (
            abs(c["steer"] - hold["steer"]) > 0.36
            or c.get("indicator", "off") != "off"
            or c["throttle"] < 0.10
        ):
            continue
        if p["timed"][-1][2] < 0.55 or c["throttle"] - hold["throttle"] < 0.08:
            continue
        moving.append((p["timed"][-1][2], name, c))
    if not moving:
        return
    keep = [min(moving)]
    if max(moving)[0] > keep[0][0] + 2:
        keep.append(max(moving))
    act = {"yield": hold, **{n: c for _, n, c in keep}}
    return act, {k: opts[k]["targetMps"] for k in act}


def select(cams, seed):
    d = cams / str(seed)
    card = json.loads((d / "complete.json").read_text())
    if (
        card.get("instrumentClock") != "continuous-60hz-v1"
        or card["odometry"] == "original"
        or not card["cameraArchive"]
    ):
        raise ValueError("Calibrated uninterrupted camera history required")
    groups = defaultdict(list)
    hist = CameraHistory()
    n = 0
    ds = hashlib.sha256()
    with (
        gzip.open(d / "camera-choices.jsonl.gz", "rt") as obs,
        gzip.open(d / "teacher-motion.jsonl.gz", "rt") as truth,
    ):
        for l, b in zip(obs, truth, strict=True):
            q, y = json.loads(l), json.loads(b)
            f = q["frame"]
            n += 1
            ds.update(l.encode())
            if hist.add(f) < PAST_TICKS:
                continue
            if q["pixels"] != y["pixels"] or f != y["frame"]:
                raise ValueError("Different teacher observations")
            v = choices(q, y)
            if not v:
                continue
            s = q["state"]
            box = (
                s["vehicle"]["wheelSpeedMps"] < 0.45,
                s["temporal"]["frontGapM"] is None,
                s["road"]["signalForOurApproach"] == "green",
            )
            rank = hashlib.sha256(f"{seed}/{f}".encode()).hexdigest()
            groups[box].append(
                (
                    rank,
                    {k: q[k] for k in ("frame", "image", "state", "query", "pixels")},
                    y["arc"],
                    v,
                )
            )
    if (
        n != card["cameraArchive"]["count"]
        or ds.hexdigest() != card["cameraArchive"]["sha256"]
    ):
        raise ValueError("Incomplete camera source")
    for group in groups.values():
        group.sort(key=lambda x: x[0], reverse=True)
    chosen = {}
    while len(chosen) < 48 and any(groups.values()):
        for group in groups.values():
            if not group:
                continue
            _, q, g, actions = group.pop()
            f = q["frame"]
            # A queue burst gets one sample per five seconds, across all strata.
            if len(chosen) < 48 and all(abs(f - prev) >= 300 for prev in chosen):
                chosen[f] = (q, g, actions)
    return chosen


def status(a):
    after = a.get("after") or {}
    if a.get("bad") or any(
        after.get(k) for k in ("red", "contacts", "collisions", "off", "disabled")
    ):
        return "incident"
    return (
        "clean"
        if not after.get("invalid")
        and (a.get("frames") == 10800 or a.get("arrived"))
        and "firstMark" in a
        else "unknown"
    )


def signed(runs):
    pairs = []
    unsafe = []
    for n in runs["2"]:
        if n == "yield":
            continue
        score = []
        bad = []
        for k in ("2", "8"):
            a, b = runs[k]["yield"], runs[k][n]
            sa, sb = status(a), status(b)
            bad.append(sa == "clean" and sb == "incident")
            if (sa, sb) != ("clean", "clean") or a["firstMark"] != b["firstMark"]:
                continue
            common = min(len(a["milestones"]), len(b["milestones"]))
            if common < 3 or not all(
                str(t) in u["at"] for u in (a, b) for t in (60, 90, 150)
            ):
                continue
            times = [
                x - y
                for x, y in zip(
                    a["milestones"][:common], b["milestones"][:common], strict=True
                )
            ]
            delta = [b["at"][str(t)] - a["at"][str(t)] for t in (60, 90, 150)] + [
                b["progressM"] - a["progressM"]
            ]
            score.append((statistics.median(times[common // 2 :]), delta))
        if any(bad) and all(status(runs[k]["yield"]) == "clean" for k in ("2", "8")):
            pairs.append(["yield", n, 3.0])
            unsafe.append(n)
            continue
        if len(score) != 2:
            continue
        for sign, ab in [(1, (n, "yield")), (-1, ("yield", n))]:
            if all(
                sign * v >= 0.6 - 1e-6 and min(sign * x for x in di) >= 3
                for v, di in score
            ):
                strength = min(3.0, min(sign * v for v, _ in score))
                pairs.append([*ab, round(strength, 4)])
    return pairs, unsafe


def run(tapes, cams, out, url, seed):
    if seed not in SEEDS:
        raise ValueError("Scored full-route traffic is excluded")
    out.mkdir(exist_ok=True, parents=True)
    selected = select(cams, seed)
    src = tapes / f"{seed}-source.jsonl"
    card = json.loads((tapes / f"{seed}-browser-receipt.json").read_text())
    if (
        card["sourceTapeSHA256"] != sha(src)
        or card["incident"]
        or not card["reachedGoal"]
    ):
        raise ValueError("Unverified instructor")
    rows = [json.loads(l) for l in src.open()]
    stats = Counter()
    targ = out / f"{seed}.jsonl"
    physical = out / f"{seed}-branches.jsonl"
    with sync_playwright() as pw, targ.open("w") as w, physical.open("w") as evidence:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = b.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/queue-credit",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/queue-credit")
            pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station:0});}""",
                seed,
            )
            photographed = {
                int(p.stem)
                for p in (cams / str(seed)).glob("*.png")
                if p.stem.isdecimal()
            }
            if (
                len(photographed)
                != json.loads((cams / str(seed) / "complete.json").read_text())[
                    "cameraArchive"
                ]["count"]
            ):
                raise ValueError("Different photograph schedule")
            current = 0
            consumed = -1
            for f, (q, g, (acts, wanted)) in sorted(selected.items()):
                idx = f // 12
                if idx + 9 >= len(rows):
                    continue
                while current < idx:
                    end = min(current + 90, idx)
                    pg.evaluate(
                        RENDERED_REPLAY,
                        [
                            [
                                rows[k]["frame"],
                                rows[k]["command"],
                                rows[k + 1]["odo"],
                                rows[k]["frame"] in photographed
                                and rows[k]["frame"] != consumed,
                            ]
                            for k in range(current, end)
                        ],
                    )
                    current = end
                rgb, bus = observe(pg)
                consumed = f
                if not equal_bus(bus, rows[idx]["bus"]):
                    raise ValueError("Camera wheel packet changed")
                with (
                    Image.open(cams / str(seed) / q["image"]) as im,
                    Image.open(io.BytesIO(rgb)) as cam,
                ):
                    if (
                        hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                        != q["pixels"]
                        or im.crop((0, 48, 624, 312)).convert("RGB").tobytes()
                        != cam.convert("RGB")
                        .resize((624, 264), Image.Resampling.BILINEAR)
                        .tobytes()
                    ):
                        raise ValueError(
                            f"Mismatch between physical fork and archived D1 camera at {seed}/{f}"
                        )
                job = dict(
                    type="teacher_wait",
                    returnSeconds=180,
                    seed=seed,
                    frame=f,
                    station=q["state"]["navigation"]["stationM"]
                    if "stationM" in q["state"]["navigation"]
                    else rows[idx]["odo"],
                    tape=[v["command"] for v in rows[idx : idx + 8]],
                    odo=[v["odo"] for v in rows[idx + 1 : idx + 9]],
                    actions=acts,
                    wanted=wanted,
                )
                runs = pg.evaluate("j=>rec.measureTeacherWait(j)", job)
                pairs, unsafe = signed(runs)
                stats["measured"] += 1
                print(
                    json.dumps(
                        dict(
                            frame=f,
                            physicalCamera=hashlib.sha256(rgb).hexdigest(),
                            pixels=q["pixels"],
                            job=job,
                            runs=runs,
                        )
                    ),
                    file=evidence,
                    flush=True,
                )
                if pairs:
                    s = q["state"]
                    stats["windows"] += 1
                    for a, bb, _ in pairs:
                        stats[a + " > " + bb] += 1
                    r = dict(
                        input=dict(
                            seed=seed,
                            section=f // 5400,
                            frame=f,
                            state=s,
                            query=q["query"],
                            menu=list(s["feasiblePaths"]),
                            pixels=q["pixels"],
                            image=str(Path(str(seed)) / q["image"]),
                        ),
                        target=dict(
                            pairs=pairs,
                            returnSeconds=180,
                            commitmentTicks=[2, 8],
                            fromRest=s["vehicle"]["wheelSpeedMps"] < 0.45,
                            futureTravelM=g[-1][1],
                            nextSpeedMps=g[-1][2],
                            unsafeReleaseNames=unsafe,
                        ),
                    )
                    print(json.dumps(r), file=w)
        finally:
            b.close()
    rep = dict(
        seed=seed,
        partial=False,
        windows=stats["windows"],
        minimumPastTicks=PAST_TICKS,
        counts=dict(stats),
        output=sha(targ),
        branches=sha(physical),
        source=card["sourceTapeSHA256"],
    )
    (out / f"{seed}-receipt.json").write_text(json.dumps(rep, indent=2))
    print(seed, dict(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tapes", "cams", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--url")
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    if a.seed is None:
        merge(a.out)
    else:
        run(**vars(a))
