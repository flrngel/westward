"""Compare native policies after identical long wheel and visual histories on independent traffic."""

import argparse, gc, gzip, hashlib, json, random
from pathlib import Path
from playwright.sync_api import sync_playwright
from collect_commitment_returns import observe, drive
from collect_fresh_choices import CollectionPolicy
from collect_recorded_maneuvers import PreviousControl, synchronize, equal_bus
from demonstration_seeds import splits
from drivers.local_vision.direct_policy import SensorPolicy
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.inertial_calibration import CalibratedGyro, WEIGHTS
from paired_policy_change import bound, digest
from teacher_queue_returns import sha

REPLAY = """items=>{for(const [fr,c,odo] of items){rec.takeTrainingInstruments();const {info:i}=rec.trialStep(c);
if(i.frame!==fr+12||Math.abs(i.odometerM-odo)>1e-6||i.collisions||i.contacts.contacts||i.disabled||
i.motion!=='road'||i.signalCrossings.some(x=>x.aspect==='red'))throw Error('Native prefix did not match the clean tape');}}"""


def prefix(source, cams, seed):
    tape = source / f"{seed}-source.jsonl"
    card = json.loads((source / f"{seed}-browser-receipt.json").read_text())
    if (
        card["sourceTapeSHA256"] != sha(tape)
        or card["incident"]
        or not card["reachedGoal"]
    ):
        raise ValueError("Unverified prefix")
    rows = []
    for l in tape.open():
        r = json.loads(l)
        rows.append((r["frame"], r["bus"], r["command"], r["odo"]))
        # Fixed map-independent selection. Sufficient wheel travel for accumulated
        # odometry error, then the first rolling low/moderate-speed exposure.
        if r["odo"] >= 10300 and 2 < r["bus"][-1]["wheelSpeedMps"] < 10:
            break
    if rows[-1][3] < 10300:
        raise ValueError("Missing registered site")
    marks = {}
    with gzip.open(cams / str(seed) / "camera-choices.jsonl.gz", "rt") as f:
        for l in f:
            q = json.loads(l)
            if q["frame"] >= rows[-1][0]:
                break
            marks[q["frame"]] = q["scene"]["map"]["markings"]
    return rows, marks, card["sourceTapeSHA256"]


def arm(page, model, nav, ck, rows, marks, seed, seconds, log):
    pol = CollectionPolicy(nav, random.Random(seed))
    pol.decision_input_schema = "road"
    pol.model = PreviousControl()
    h = pol.harness
    if (ck / WEIGHTS).exists():
        h.inertial_calibration = CalibratedGyro(ck / WEIGHTS)
    # Only prior wheel, applied actuation and visual markings are supplied. The
    # operator pose, traffic table and arrival labels never enter the harness.
    cut = len(rows) - 1 - 50
    for fr, bus, c, _ in rows[:cut]:
        h.ingest_instruments(bus)
        if fr in marks:
            h.route.register_paint(marks[fr])
        h.route.observe(bus[-1]["wheelSpeedMps"])
        h.applied_rack_request = 450 * c["steer"]
    mem = (None, 0)
    for i in range(cut, len(rows) - 1):
        fr, bus, c, _ = rows[i]
        rgb, tr = observe(page)
        if not equal_bus(bus, tr):
            raise ValueError("Different warm camera clock")
        _, _, _, r = pol.decide(rgb, tr)
        mem = synchronize(pol, r, c, mem)
        pol.model.indicator = c.get("indicator", "off")
        h.applied_rack_request = 450 * c["steer"]
        post = drive(page, c)
        if any(post["incidents"]) or abs(post["odometerM"] - rows[i + 1][3]) > 1e-6:
            raise ValueError("Different physical prefix")
    pol.model = model
    model.engine.adapter = ManeuverAdapter(ck)
    pol.planner.compare_visible_lanes = model.engine.adapter.lanes is not None
    pol.intent.active = {}
    pol.recent_context = []
    state = page.evaluate("rec.trialState()")
    initial = state["remainingM"]
    first = None
    calls = 0
    danger = [0] * 6
    trace = []
    elapsed = 0
    with log.open("w") as dest:
        for k in range(seconds * 5):
            if k % 20 == 0:
                bound()
            rgb, bus = observe(page)
            camera = hashlib.sha256(rgb).hexdigest()
            if k == 0:
                first = dict(frame=rows[-1][0], pixels=camera, bus=bus)
            cmd, _, _, r = pol.decide(rgb, bus)
            e = r["decisionInterval"]
            calls += int(e["modelCalled"])
            if e["authority"] == "guard" and list(r["modelInput"]["feasiblePaths"]) != [
                "yield"
            ]:
                raise ValueError("Invalid mandatory choice")
            current = drive(page, cmd)
            elapsed += 12
            if current["frame"] != rows[-1][0] + elapsed:
                raise ValueError("Skipped native wheel packets")
            danger = list(map(max, danger, current["incidents"]))
            trace.append((camera, cmd))
            print(
                json.dumps(
                    dict(
                        frame=current["frame"],
                        camera=camera,
                        applied=cmd,
                        action=e["maneuver"],
                        authority=e["authority"],
                        crossTrackM=r["observation"]["routeEstimate"]["crossTrackM"],
                        progressM=initial - current["remainingM"],
                        incidents=danger,
                    )
                ),
                file=dest,
            )
            if any(danger):
                break
    return (
        first,
        trace,
        dict(
            frames=elapsed,
            calls=calls,
            progressM=initial - current["remainingM"],
            incidents=danger,
        ),
    )


def compare(source, cams, base, candidate, out, url, seconds):
    out.mkdir(exist_ok=True, parents=True)
    rep = dict(
        reference=digest(base),
        candidate=digest(candidate),
        seconds=seconds,
        trials=[],
        passed=False,
    )
    # The calibration changes only the sensor estimator in this paired study.
    if any(
        sha(base / p.name) != sha(p)
        for p in candidate.glob("*.safetensors")
        if p.name != WEIGHTS
    ):
        raise ValueError("Different native heads")
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        model = None
        try:
            pg = b.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/long-wheel-trial",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/long-wheel-trial")
            for seed in splits(True)["validation"] + splits(True)["test"]:
                rows, marks, origin = prefix(source, cams, seed)
                nav = pg.evaluate(
                    """async seed=>{if(!window.rec){const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});}return rec.resetTrial({seed,station:0});}""",
                    seed,
                )
                if model is None:
                    model = SensorPolicy(
                        nav, checkpoint=base, decision_input_schema="road"
                    ).model
                cutoff = len(rows) - 1 - 50
                for i in range(0, cutoff, 120):
                    pg.evaluate(
                        REPLAY,
                        [
                            [rows[k][0], rows[k][2], rows[k + 1][3]]
                            for k in range(i, min(i + 120, cutoff))
                        ],
                    )
                snap = pg.evaluate("rec.saveTrainingView()")
                try:
                    results = []
                    for name, ck in [("reference", base), ("candidate", candidate)]:
                        pg.evaluate("i=>rec.restoreTrainingView(i)", snap)
                        results.append(
                            arm(
                                pg,
                                model,
                                nav,
                                ck,
                                rows,
                                marks,
                                seed,
                                seconds,
                                out / f"{seed}-{name}.jsonl",
                            )
                        )
                        gc.collect()
                finally:
                    pg.evaluate("i=>rec.releaseTrainingView(i)", snap)
                a, z = results
                if a[0] != z[0]:
                    raise ValueError("First cameras or bus differ")
                diverged = None
                for k, ((ca, ac), (cb, bc)) in enumerate(zip(a[1], z[1])):
                    if ca != cb:
                        raise ValueError("Camera diverged before control")
                    if ac != bc:
                        diverged = k * 12
                        break
                q = dict(
                    seed=seed,
                    first=rows[-1][0],
                    prefix=origin,
                    camera=a[0]["pixels"],
                    priorPaintPackets=len(marks),
                    reference=a[2],
                    candidate=z[2],
                    changedAfterFrames=diverged,
                    gainM=z[2]["progressM"] - a[2]["progressM"],
                )
                rep["trials"].append(q)
                (out / "comparison.json").write_text(json.dumps(rep, indent=2))
                print(q, flush=True)
        finally:
            b.close()
    rr = rep["trials"]
    rep["passed"] = (
        len(rr) == 2
        and all(
            z["candidate"]["frames"] == 60 * seconds
            and not any(z["candidate"]["incidents"])
            for z in rr
        )
        and any(z["changedAfterFrames"] is not None for z in rr)
        and sum(z["gainM"] for z in rr) >= 8
    )
    (out / "comparison.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "cams", "base", "candidate", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--seconds", type=int, default=115)
    compare(**vars(p.parse_args()))
