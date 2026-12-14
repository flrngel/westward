"""Photograph actual checked D1 menus; supervise them from later measured motions only."""

from verified_teacher_plan import header
import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from playwright.sync_api import sync_playwright
from collect_commitment_returns import observe, drive
from collect_fresh_choices import CollectionPolicy
from collect_queue_approaches import SKIP
from collect_recorded_maneuvers import PreviousControl, equal_bus, synchronize
from demonstrated_lanes import coverage
from demonstration_seeds import SEEDS
from motion_preferences import source_windows
from control_preferences import force
from teacher_queue_returns import sha
from drivers.local_vision.recovery_control import maneuver_command
from drivers.local_vision.learned_preview import PreviewForest, FILE
from drivers.local_vision.memory_pressure import footprint, require_headroom


def run(
    corpus,
    ck,
    out,
    seed,
    url,
    seconds,
    archive_scenes=False,
    pacing=False,
    odometry=None,
    inspect_lanes=False,
    queue_departure=None,
):
    if seed not in SEEDS:
        raise ValueError("Independent demonstrations only")
    tape = corpus / f"{seed}-source.jsonl"
    card = json.loads((corpus / f"{seed}-browser-receipt.json").read_text())
    if (
        not card["reachedGoal"]
        or card["incident"]
        or sha(tape) != card["sourceTapeSHA256"]
    ):
        raise ValueError("Invalid teacher")
    h = header(corpus, seed)
    n = h["stats"]["ticks"]
    if pacing:
        from pacing_windows import schedule

        mask, plan = schedule(tape, n)
    else:
        mask, plan = coverage(tape, n, focused=True)
    if plan["tickMaskSHA256"] != h["coverage"]["tickMaskSHA256"]:
        raise ValueError("Camera selection changed")
    src = list(source_windows(tape.open()))
    n = min(n, len(src) - 1, 5 * seconds if seconds else n)
    folder = out / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    from preview_refusals import Rejections

    diag = Rejections()
    counts = Counter()
    cv2.setNumThreads(1)
    from camera_plan_archive import CameraArchive

    arch = CameraArchive(folder, seed) if archive_scenes else None
    with sync_playwright() as pw, (folder / "choices.jsonl").open("w") as sink:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = b.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/lane-preview-training",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/lane-preview-training")
            nav = pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});return rec.resetTrial({seed,station:0})}""",
                seed,
            )
            p = CollectionPolicy(nav, random.Random(seed))
            p.decision_input_schema = "road"
            if odometry:
                from drivers.local_vision.inertial_calibration import CalibratedGyro

                p.harness.inertial_calibration = CalibratedGyro(odometry)
            p.planner.compare_visible_lanes = inspect_lanes
            if queue_departure:
                from drivers.local_vision.queue_departure import QueueDeparture

                p.queue_departure = QueueDeparture(queue_departure)
            p.model = PreviousControl()
            p.learned_preview = None if arch else PreviewForest(ck / FILE)
            if arch:
                p.observe_planning_input = arch.capture
            memory = (None, 0)
            k = 0
            while k < n:
                if k % 50 == 0:
                    require_headroom()
                    if footprint(os.getpid()) > 4 * 1024**3:
                        raise MemoryError("Exceeded the collector memory bound")
                if not mask[k]:
                    j = k + 1
                    while j < n and not mask[j] and j - k < 100:
                        j += 1
                    pg.evaluate(
                        SKIP,
                        [
                            dict(
                                frame=src[i][0]["frame"],
                                bus=src[i][0]["bus"],
                                command=src[i][0]["command"],
                                after=src[i + 1][0]["odo"],
                            )
                            for i in range(k, j)
                        ],
                    )
                    for q, _ in src[k:j]:
                        p.harness.ingest_instruments(q["bus"])
                        p.harness.applied_rack_request = 450.0 * q["command"]["steer"]
                        p.harness.route.observe(q["bus"][-1]["wheelSpeedMps"])
                        p.model.indicator = q["command"].get("indicator", "off")
                    if j < n and mask[j]:
                        p.intent.active = {}
                        p.recent_context = []
                        memory = (None, 0)
                    k = j
                    continue
                q, arc = src[k]
                fr = q["frame"]
                rgb, bus = observe(pg)
                if not equal_bus(bus, q["bus"]):
                    raise ValueError("Changed wheel history")
                p.model.image = None
                if arch:
                    arch.frame = fr
                cmd, _, _, row = p.decide(rgb, bus)
                if arch:
                    arch.target(fr, arc, q["command"], bus, row["modelViewSHA256"])
                s = row["modelInput"]
                sc = row["roadScene"]
                ob = row["observation"]
                v = ob["vehicle"]
                counts["photos"] += 1
                if not arch and counts["photos"] % 5 == 1:
                    changed = p.planner.change_from is not None or bool(
                        p.planner.tight_flank
                    )
                    # Use the original menu and pre-proposal scene for a parallel audit.
                    if "track_lane" not in s["feasiblePaths"]:
                        if diag.measure(
                            p.learned_preview, s, sc, ob, p.harness.ground, changed
                        ):
                            counts["changed after intent commit"] += 1
                    if counts["photos"] % 50 == 1:
                        (folder / "refusals.json").write_text(
                            json.dumps(diag.count, indent=2)
                        )
                if arc is not None and "track_lane" in s["feasiblePaths"]:
                    counts["offered"] += 1
                    if p.model.image is not None:
                        im = p.model.image
                        pix = hashlib.sha256(im.tobytes()).hexdigest()
                        if pix != row["modelViewSHA256"]:
                            raise ValueError("Changed decision photograph")
                        name = f"{fr}.png"
                        im.save(folder / name)
                        measured = {}
                        ground = np.asarray(arc)
                        for z in sc["plans"]:
                            n1 = z["name"]
                            if not z["allowed"] or n1 not in s["feasiblePaths"]:
                                continue
                            control = maneuver_command(
                                n1,
                                z,
                                v,
                                ob["vision"],
                                ob["routeEstimate"],
                                sc,
                                ob["surround"]["cornerHazard"],
                            )
                            timed = np.asarray([[0, 0, 0], *z["timed"]])
                            ts = np.arange(1, 16) * 0.2
                            pos = np.stack(
                                [
                                    np.interp(ts, timed[:, 0], timed[:, i])
                                    for i in (1, 2)
                                ],
                                axis=1,
                            )
                            err = np.linalg.norm(pos - ground[:, :2], axis=1)
                            measured[n1] = dict(
                                ade3=float(err.mean()),
                                ade1=float(err[:5].mean()),
                                end=float(err[-1]),
                                force=float(
                                    abs(
                                        force(control, v["wheelSpeedMps"])
                                        - force(q["command"], v["wheelSpeedMps"])
                                    )
                                ),
                                steer=abs(control["steer"] - q["command"]["steer"]),
                                forwardM=float(pos[-1, 1]),
                            )
                        print(
                            json.dumps(
                                dict(
                                    input=dict(
                                        seed=seed,
                                        section=k // 450,
                                        frame=fr,
                                        state=s,
                                        query=row["modelQuery"],
                                        menu=list(s["feasiblePaths"]),
                                        pixels=pix,
                                        image=str((folder / name).relative_to(out)),
                                    ),
                                    measured=measured,
                                    teacherProgressM=float(ground[-1, 1]),
                                    camera=hashlib.sha256(rgb).hexdigest(),
                                )
                            ),
                            file=sink,
                            flush=True,
                        )
                        counts["model exposures"] += 1
                memory = synchronize(p, row, q["command"], memory)
                p.model.indicator = q["command"].get("indicator", "off")
                p.harness.applied_rack_request = 450.0 * q["command"]["steer"]
                post = drive(pg, q["command"])
                if (
                    any(post["incidents"])
                    or abs(post["odometerM"] - src[k + 1][0]["odo"]) > 1e-6
                ):
                    raise ValueError("Original teacher drive changed")
                k += 1
                if counts["photos"] % 200 == 0:
                    print(seed, k, dict(counts), flush=True)
        finally:
            b.close()
            if arch:
                arch.close()
    (folder / "complete.json").write_text(
        json.dumps(
            dict(
                stats=counts,
                source=sha(tape),
                model=None if arch else sha(ck / FILE),
                ticks=n,
                schedule=plan["tickMaskSHA256"],
                instrumentClock="continuous-60hz-v1",
                inspectLanes=inspect_lanes,
                queueDeparture=sha(queue_departure) if queue_departure else None,
                odometry=sha(odometry) if odometry else "original",
                cameraArchive=(
                    dict(count=arch.n, sha256=arch.digest.hexdigest()) if arch else None
                ),
            )
        )
    )
    print(seed, dict(counts), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "ck", "out"):
        a.add_argument(k, type=Path)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--url", required=True)
    a.add_argument("--seconds", type=int)
    a.add_argument("--archive-scenes", action="store_true")
    a.add_argument("--odometry", type=Path)
    a.add_argument("--pacing", action="store_true")
    a.add_argument("--inspect-lanes", action="store_true")
    a.add_argument("--queue-departure", type=Path)
    args = a.parse_args()
    if not args.archive_scenes:
        run(**vars(args))
    else:
        import fcntl
        from camera_plan_archive import reuse_complete

        destination = args.out / str(args.seed)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / ".capture.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if reuse_complete(
                args.corpus,
                args.out,
                args.seed,
                args.seconds,
                args.pacing,
                clock="continuous-60hz-v1",
                inspect_lanes=args.inspect_lanes,
                queue_departure=sha(args.queue_departure)
                if args.queue_departure
                else "none",
                odometry=sha(args.odometry) if args.odometry else "original",
            ):
                print(
                    "Reused verified real camera and wheel archive",
                    args.seed,
                    flush=True,
                )
            else:
                run(**vars(args))
