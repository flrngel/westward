"""Compare native policies after identical long wheel and visual histories on independent traffic."""

import argparse, gc, gzip, hashlib, json, random
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from camera_tape_replay import REPLAY, RENDERED_REPLAY
from drivers.local_vision.queue_departure import (
    FILE as QUEUE_FILE,
    QueueDeparture,
    departure_probability,
)
from collect_commitment_returns import observe, drive
from collect_fresh_choices import CollectionPolicy
from collect_recorded_maneuvers import PreviousControl, synchronize, equal_bus
from demonstration_seeds import splits
from drivers.local_vision.direct_policy import SensorPolicy
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.lane_decisions import FILE as LANE_FILE
from drivers.local_vision.inertial_calibration import CalibratedGyro, WEIGHTS
from paired_policy_change import bound, digest
from teacher_queue_returns import sha


def pass_site(cams, seed, require_proceed=False):
    """Select before looking at the actions or future outcomes of either arm."""
    with gzip.open(cams / str(seed) / "camera-choices.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            paths = row["state"]["feasiblePaths"]
            if row["frame"] < 600 or (require_proceed and "proceed" not in paths):
                continue
            matches = [name for name, v in paths.items() if "overtake" in v]
            if len(matches) == 1:
                return row["frame"], matches[0]
    return None


def prefix(source, cams, seed, target_frame=None):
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
        if (target_frame is not None and r["frame"] == target_frame) or (
            target_frame is None
            and r["odo"] >= 10300
            and 2 < r["bus"][-1]["wheelSpeedMps"] < 10
        ):
            break
    if (target_frame is None and rows[-1][3] < 10300) or (
        target_frame is not None and rows[-1][0] != target_frame
    ):
        raise ValueError("Missing registered site")
    marks = {}
    with gzip.open(cams / str(seed) / "camera-choices.jsonl.gz", "rt") as f:
        for l in f:
            q = json.loads(l)
            if q["frame"] >= rows[-1][0]:
                break
            marks[q["frame"]] = q["scene"]["map"]["markings"]
    return rows, marks, card["sourceTapeSHA256"]


class NoPassingChoice(Exception):
    """The live reconstruction no longer offers the registered comparison."""


def arm(page, model, nav, ck, rows, marks, seed, seconds, log, passing_horizon=False,
        first_pass=None, initial_alternative=None, photograph=None, corner_envelope=False, scout=None):
    pol = CollectionPolicy(nav, random.Random(seed))
    pol.decision_input_schema = "road"
    pol.model = PreviousControl()
    pol.planner.compare_visible_lanes = (ck / LANE_FILE).is_file()
    if pol.planner.compare_visible_lanes:
        from safetensors import safe_open
        with safe_open(ck / LANE_FILE, framework="numpy") as f:
            pol.planner.compare_route_return = f.metadata()["schema"] == "westward-entry-and-return-v1"
    if (ck / QUEUE_FILE).is_file():
        pol.queue_departure = QueueDeparture(ck / QUEUE_FILE)
    h = pol.harness
    if (ck / WEIGHTS).exists():
        h.inertial_calibration = CalibratedGyro(ck / WEIGHTS)
    # Only prior wheel, applied actuation and visual markings are supplied. The
    # operator pose, traffic table and arrival labels never enter the harness.
    if scout is not None:
        from collect_early_lane_sites import LaneKeeper
        pol.model = LaneKeeper()
        pol.describe_passing_lanes = True
        pol.planner.compare_visible_lanes = False
        pol.planner.compare_route_return = False
        for i, (fr, bus, cmd, _) in enumerate(rows[:-1]):
            rgb, actual = observe(page)
            if hashlib.sha256(rgb).hexdigest() != scout[fr] or not equal_bus(bus, actual):
                raise ValueError(f"Unmatched scout sensors at frame {fr}")
            selected, _, _, _ = pol.decide(rgb, actual)
            if selected != cmd:
                raise ValueError(f"Unmatched scout controls at frame {fr}")
            post = drive(page, selected)
            if any(post["incidents"]) or abs(post["odometerM"]-rows[i+1][3]) > 1e-6:
                raise ValueError("Different physical scout prefix")
    else:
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
    lanes = model.engine.adapter.lanes
    pol.planner.compare_visible_lanes = lanes is not None and "entryVetoOnly" not in lanes.model and "nativeMenuOnly" not in lanes.model
    pol.planner.compare_route_return = pol.planner.compare_visible_lanes and getattr(lanes, "route_returns", False)
    pol.describe_passing_lanes = passing_horizon or (lanes is not None and "horizonInput" in lanes.model)
    pol.planner.protect_unresolved_corner = corner_envelope
    pol.intent.active = {}
    pol.recent_context = []
    capture = {}
    if first_pass:
        def remember(state, query, scene, packet, grid, changing, image):
            if first_pass not in state["feasiblePaths"] or "proceed" not in state["feasiblePaths"] or changing:
                raise NoPassingChoice("The current camera does not certify both starting choices")
            capture["image"] = image
        pol.observe_planning_input = remember
        pol.initial_alternative = initial_alternative
    state = page.evaluate("rec.trialState()")
    initial = state["remainingM"]
    first = None
    calls = 0
    certified = offers = taken = lanes = pass_calls = 0
    danger = [0] * 6
    trace = []
    elapsed = 0
    first_sequence = None
    midpoint = None
    with log.open("w") as dest:
        for k in range(seconds * 5):
            if k % 20 == 0:
                bound()
            rgb, bus = observe(page)
            camera = hashlib.sha256(rgb).hexdigest()
            if k == 0:
                if scout is not None and (camera != scout[rows[-1][0]] or not equal_bus(bus, rows[-1][1])):
                    raise ValueError("Different scout fork sensors")
                first = dict(frame=rows[-1][0], pixels=camera, bus=bus)
            cmd, _, _, r = pol.decide(rgb, bus)
            e = r["decisionInterval"]
            if first_pass and k == 0:
                del pol.observe_planning_input
                im = capture.pop("image")
                if not e["modelCalled"] or e["maneuver"] not in ("proceed", first_pass):
                    raise NoPassingChoice("Native D1 made a different initial decision")
                if not r["modelInput"]["feasiblePaths"][first_pass].get("passingLane"):
                    raise NoPassingChoice("No camera and navigation pass-horizon description")
                if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() != r["modelViewSHA256"]:
                    raise ValueError("Mismatched native photograph")
                if photograph is not None:
                    im.save(photograph)
                first.update(pixelsModel=r["modelViewSHA256"], modelInput=r["modelInput"], query=r["modelQuery"])
                first_sequence = e["sequence"]
            if first_pass and (e["authority"] == "experiment") != (bool(initial_alternative) and e["sequence"] == first_sequence):
                raise ValueError("An experimental action persisted outside its registered first intent")
            calls += int(e["modelCalled"])
            passing = [k for k, v in r["modelInput"]["feasiblePaths"].items() if "overtake" in v]
            pass_calls += int(bool(passing) and e["modelCalled"])
            lanes += int(e["maneuver"] in ("change_left", "change_right"))
            evidence = r["observation"]["vision"].get("observedQueueDeparture")
            offer = (
                r["modelInput"]["feasiblePaths"]
                .get("follow", {})
                .get("observedQueueDeparture")
            )
            certified += evidence is not None
            offers += offer is not None
            taken += offer is not None and e["maneuver"] == "follow"
            if e["authority"] == "guard" and list(r["modelInput"]["feasiblePaths"]) != [
                "yield"
            ]:
                raise ValueError("Invalid mandatory choice")
            current = drive(page, cmd)
            elapsed += 12
            if elapsed == 30 * seconds:
                midpoint = initial - current["remainingM"]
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
                        optionalOvertakes=passing,
                        crossTrackM=r["observation"]["routeEstimate"]["crossTrackM"],
                        progressM=initial - current["remainingM"],
                        queueDeparture=evidence,
                        queueFollowOffered=offer is not None,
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
            queueCertified=certified,
            queueFollowOffered=offers,
            queueFollowTaken=taken,
            laneChangeTicks=lanes,
            optionalPassCalls=pass_calls,
            midpointM=midpoint,
            progressM=initial - current["remainingM"],
            incidents=danger,
        ),
    )


def compare(
    source,
    cams,
    base,
    candidate,
    out,
    url,
    seconds,
    queue_examples=None,
    lane_examples=None,
    passing_horizon=False,
    pass_weights=False,
    corner_envelope=False,
):
    out.mkdir(exist_ok=True, parents=True)
    rep = dict(
        reference=digest(base),
        candidate=digest(candidate),
        seconds=seconds,
        trials=[],
        passed=False,
    )
    # The calibration changes only the sensor estimator in this paired study.
    if sum(map(bool, (queue_examples, lane_examples, passing_horizon, pass_weights, corner_envelope))) > 1:
        raise ValueError("Evaluate one native change at a time")
    if (passing_horizon or corner_envelope) and digest(base) != digest(candidate):
        raise ValueError("The isolated prompt comparison requires identical D1 weights")
    excluded = LANE_FILE if lane_examples or pass_weights else QUEUE_FILE if queue_examples else WEIGHTS
    if {p.name for p in base.glob("*.safetensors") if p.name != excluded} != {
        p.name for p in candidate.glob("*.safetensors") if p.name != excluded
    } or any(
        sha(base / p.name) != sha(p)
        for p in candidate.glob("*.safetensors")
        if p.name != excluded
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
                target = None
                if passing_horizon or pass_weights or corner_envelope:
                    # The first genuinely checked, discretionary native pass is independent of
                    # future returns and of either current model's answer to this photograph.
                    site = pass_site(cams, seed)
                    if site is None:
                        raise ValueError("No eligible native overtake on this evaluation trip")
                    target, _ = site
                if lane_examples:
                    # First checked camera site on the independent trip; outcomes are never used for placement.
                    from checked_lane_returns import candidates

                    _, sites = candidates(lane_examples, seed)
                    target = next(j["frame"] for j in sites if j["frame"] >= 720)
                if queue_examples:
                    # Register at the first camera-only certificate, without selecting by physical outcome.
                    with np.load(
                        queue_examples / f"{seed}.npz", allow_pickle=False
                    ) as saved:
                        xx, yy = saved["x"], saved["y"]
                        if str(saved["source"]) != sha(source / f"{seed}-source.jsonl"):
                            raise ValueError("Unlike site tapes")
                    optical = QueueDeparture(candidate / QUEUE_FILE)
                    hit = (
                        (
                            departure_probability(xx, optical.model)
                            >= optical.model["threshold"][0]
                        )
                        & (xx[:, 2] >= 2.95)
                        & (xx[:, 2] <= 4.7)
                        & (yy[:, 4] > 0)
                        & (yy[:, 0] >= 720)
                    )
                    target = int(yy[np.flatnonzero(hit)[0], 0])
                rows, marks, origin = prefix(source, cams, seed, target)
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
                        RENDERED_REPLAY if queue_examples or lane_examples or passing_horizon or pass_weights or corner_envelope else REPLAY,
                        [
                            [rows[k][0], rows[k][2], rows[k + 1][3]]
                            + (
                                [rows[k][0] in marks]
                                if queue_examples or lane_examples or passing_horizon or pass_weights or corner_envelope
                                else []
                            )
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
                                passing_horizon=pass_weights or ((passing_horizon or corner_envelope) and name == "candidate"),
                                corner_envelope=corner_envelope and name == "candidate",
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
    if lane_examples:
        rep["passed"] = (
            len(rr) == 2
            and all(
                a["frames"] == 60 * seconds and not any(a["incidents"])
                for q in rr
                for a in (q["candidate"], q["reference"])
            )
            and any(q["changedAfterFrames"] is not None for q in rr)
            and sum(q["candidate"]["laneChangeTicks"] for q in rr) > 0
            and sum(q["gainM"] for q in rr) >= 0
        )
    if queue_examples:
        rep["passed"] = (
            len(rr) == 2
            and all(
                arm["frames"] == 60 * seconds and not any(arm["incidents"])
                for row in rr
                for arm in (row["reference"], row["candidate"])
            )
            and any(row["changedAfterFrames"] is not None for row in rr)
            and sum(row["candidate"]["queueFollowTaken"] for row in rr) > 0
            and sum(row["candidate"]["progressM"] for row in rr)
            >= 0.97 * sum(row["reference"]["progressM"] for row in rr)
        )
    if passing_horizon or pass_weights or corner_envelope:
        rep["passed"] = (
            len(rr) == 2
            and all(v["frames"] == 60 * seconds and not any(v["incidents"])
                    and v["optionalPassCalls"] > 0
                    for row in rr for v in (row["reference"], row["candidate"]))
            and min(row["gainM"] for row in rr) >= -20
            and sum(row["gainM"] for row in rr) >= 20
        )
    if corner_envelope:
        recovered=[q for q in rr if any(q["reference"]["incidents"])]
        rep["passed"]=(len(rr)==2 and all(q["candidate"]["frames"]==60*seconds
            and not any(q["candidate"]["incidents"]) and q["candidate"]["calls"]>0 for q in rr)
            and len(recovered)==1 and recovered[0]["gainM"]>=20
            and all(q["gainM"]>=-20 for q in rr) and sum(q["gainM"] for q in rr)>20)
    (out / "comparison.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "cams", "base", "candidate", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--queue-examples", type=Path)
    p.add_argument("--lane-examples", type=Path)
    p.add_argument("--corner-envelope",action="store_true",help="Test the measured close-corner failure with D1 in both arms.")
    p.add_argument("--pass-weights", action="store_true", help="Isolate trained preferences at natural passing sites with identical prospective lane information.")
    p.add_argument("--passing-horizon", action="store_true",help="Compare factual passing-lane context at independent native overtake opportunities.")
    p.add_argument("--seconds", type=int, default=115)
    compare(**vars(p.parse_args()))
