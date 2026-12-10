"""Recover D1 training menus on a demonstrated trip using only prior onboard history."""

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
from control_preferences import target as control_target
from commitment_preferences import target as duration_target
from demonstrated_lanes import LaneHistory, coverage
from demonstrated_lanes import label as measured_lane_choice
from demonstration_seeds import SEEDS
from motion_envelope import record as record_envelope
from motion_preferences import source_windows, teach
from pacing_windows import schedule as pacing_schedule
from pacing_shards import claim as claim_shard
from playwright.sync_api import sync_playwright

from drivers.local_vision.windshield_expansion import ExpansionHistory
from drivers.local_vision.windshield_clearance import SilhouetteHistory, sweep_features
from drivers.local_vision.lane_traffic import observed_choices
from drivers.local_vision.memory_pressure import footprint, require_headroom
from drivers.local_vision.road_scene import path_axes

cv2.setNumThreads(1)


class PreviousControl:
    """Approximate the prior manual intent for context. Never sees a future label."""

    def __init__(self):
        self.image = None
        self.indicator = "off"

    def system_one(self, state, query, media):
        self.image = media[0]
        paths, bus = state["feasiblePaths"], state["vehicle"]
        change = "change_" + self.indicator
        straight = [
            k
            for k in paths
            if k not in ("abort_change", "back_off") and not k.startswith("change_")
        ]
        if change in paths:
            selected = change
        elif straight:
            speed = max(0, bus["wheelSpeedMps"])
            aim = max(0, speed + 3 * (bus["throttle"] * 3.5 - bus["brake"] * 6.0))
            selected = min(
                straight, key=lambda k: abs(paths[k]["targetMph"] * 0.44704 - aim)
            )
        else:
            selected = next(iter(paths))
        return {
            "answers": {
                "maneuver": {
                    "choice": selected,
                    "probabilities": {k: float(k == selected) for k in paths},
                }
            }
        }


def measured_lane(row):
    scene = row["roadScene"]
    if scene["crosswalk"] or (
        scene["junction"] and abs(scene["junction"]["distanceM"]) < 18
    ):
        return None
    way = next(
        (a for a in scene["map"]["laneOptions"] if a["range"][0] <= 1 < a["range"][1]),
        None,
    )
    if not way:
        return None
    center = scene["itineraryLaneCenterM"]
    sides = [0, *way["shifts"]]
    found = min(sides, key=lambda s: abs(center + s * way["pitch"]))
    return found if abs(center + found * way["pitch"]) < 0.68 else None


def synchronize(policy, row, applied, memory):
    """Resolve manual lane intent from observed paint and the last applied indicator."""
    estimate = measured_lane(row)
    prev, count = memory
    count = count + 1 if estimate is not None and estimate == prev else 1
    if estimate is not None and count >= 3:
        side = estimate
        way = next(
            w
            for w in row["roadScene"]["map"]["laneOptions"]
            if w["range"][0] <= 1 < w["range"][1]
        )
        choices = [0, *way["shifts"]]
        indicator = applied.get("indicator", "off")
        target = side + (
            1 if indicator == "right" else -1 if indicator == "left" else 0
        )
        if target not in choices:
            target = side
        policy.planner.lane_side = target
        policy.planner.change_from = side if target != side else None
    return estimate, count


def supervise(row, target):
    timings = {p["name"]: p["timed"] for p in row["roadScene"]["plans"] if p["allowed"]}
    ds = []
    for n in row["modelInput"]["feasiblePaths"]:
        path = timings[n]
        cost = 0.0
        for horizon, idx, weight in (("future1", 3, 0.38), ("future3", 11, 1.0)):
            ax, az = target[horizon][:2]
            _, px, pz = path[idx]
            cost += weight * math.hypot(1.9 * (ax - px), az - pz)
        ds.append((cost, n))
    ds.sort()
    return ds


def equal_bus(a, b):
    return len(a) == len(b) and all(
        set(x) == set(y)
        and all(
            abs(v - y[k]) <= 2e-7 if type(v) in (int, float) else v == y[k]
            for k, v in x.items()
        )
        for x, y in zip(a, b, strict=True)
    )


def read_source(lines):
    for line in lines:
        yield json.loads(line)


def section(k):
    return k // 450


def photographed(k):
    # Fixed across seeds and outcomes. Five samples per second.
    return k % 450 < 125


def record_intent(
    future_lane, k, active, row, image, output, corpus, intents, stats, seed
):
    scene = row["roadScene"]
    registered_side = measured_lane(row)
    stats["adjacent measured"] += registered_side in (-1, 1)
    if registered_side is not None:
        old_center = path_axes(scene["lane"], 0)[0]
        way = next(
            w for w in scene["map"]["laneOptions"] if w["range"][0] <= 1 < w["range"][1]
        )
        inferred = min(
            [0, *way["shifts"]],
            key=lambda d: abs(old_center + d * way["pitch"]),
        )
        stats["shifted centre disagreed"] += inferred != registered_side

    def make():
        if not active or image is None or registered_side != 0:
            return
        way = next(
            w for w in scene["map"]["laneOptions"] if w["range"][0] <= 1 < w["range"][1]
        )
        if not way["shifts"] or abs(scene.get("laneOffsetFromItineraryM", 0)) > 0.6:
            return
        pairs = observed_choices(
            scene["lane"],
            scene["map"]["laneOptions"],
            scene["actors"],
            row["modelInput"]["vehicle"]["wheelSpeedMps"],
            way["pitch"],
        )
        if not pairs:
            return
        im = image.copy()
        pixels = hashlib.sha256(im.tobytes()).hexdigest()
        if pixels != row["modelViewSHA256"]:
            raise ValueError("Wrong intent camera montage")
        return {
            "sides": list(pairs),
            "pairs": pairs,
            "im": im,
            "input": {
                "seed": seed,
                "frame": k * 12,
                "section": section(k),
                "menu": list(row["modelInput"]["feasiblePaths"]),
                "query": row["modelQuery"],
                "pixels": pixels,
                "state": row["modelInput"],
            },
        }

    def save(point, outcome, values):
        im = point.pop("im")
        inp = point.pop("input")
        path = output / f"{inp['frame']:07}.png"
        if not path.exists():
            im.save(path)
        inp["image"] = str(path.relative_to(corpus))
        intents.write(
            json.dumps(
                {
                    "input": inp,
                    "visibleLanePairs": point["pairs"],
                    "target": {
                        "occupiedLaneAfter8s": outcome,
                        "observedLaneHistory": values,
                    },
                }
            )
            + "\n"
        )
        stats["later lane " + str(outcome)] += 1

    future_lane.advance(
        k,
        registered_side,
        row["modelInput"]["navigation"]["street"],
        make,
        save,
    )


def run(
    page,
    corpus,
    seed,
    seconds,
    event_windows=False,
    focused=False,
    control_targets=False,
    duration_targets=False,
    envelope=False,
    pacing_events=False,
):
    if seed not in SEEDS:
        raise ValueError("Unregistered training traffic")
    output = corpus / f"camera-{seed}"
    output.mkdir(parents=True, exist_ok=True)
    tape = corpus / f"{seed}-source.jsonl"
    with tape.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if control_targets or duration_targets or envelope:
        full = json.loads((corpus / f"{seed}-browser-receipt.json").read_text())
        if (
            full["seed"] != seed
            or not full["reachedGoal"]
            or full["incident"]
            or full["sourceTapeSHA256"] != digest
            or seconds > full["seconds"]
        ):
            raise ValueError(
                "Control labels require the verified tape of a completed clean drive"
            )
    plan = page.evaluate("seed=>rec.resetTrial({seed,station:0})", seed)
    policy = CollectionPolicy(plan, random.Random(seed))
    policy.decision_input_schema = "road"
    policy.model = PreviousControl()
    if pacing_events and (not duration_targets or focused):
        raise ValueError(
            "Pacing histories require their own duration collection schedule"
        )
    event_windows = event_windows or focused or pacing_events
    policy.planner.compare_visible_lanes = event_windows
    mask, window_plan = (
        pacing_schedule(tape, 5 * seconds)
        if pacing_events
        else coverage(tape, 5 * seconds, focused=focused)
        if event_windows
        else (None, None)
    )
    if event_windows:
        with tape.open() as source:
            indicators = [
                json.loads(l)["command"].get("indicator", "off") for l in source
            ]
    stats = Counter()
    warm = 0
    last_lane = -100
    future_lane = LaneHistory()
    observed_expansion = ExpansionHistory() if envelope else None
    silhouettes = SilhouetteHistory() if envelope else None
    raw = hashlib.sha256()
    memory = None, 0
    last_saved = -100
    last_duration = -100
    last_control = -100
    last_motion = -100
    n = 0
    with (
        tape.open() as f,
        (output / "lanes.partial").open("w") as lanes,
        (output / "intent.partial").open("w") as intents,
        (output / "labels.partial").open("w") as sink,
        (output / "motion.partial").open("w") as motion,
        (output / "controls.partial").open("w") as controls,
        (output / "duration.partial").open("w") as duration,
        (output / "envelope.partial").open("w") as envelopes,
    ):
        for k, (q, arc) in enumerate(source_windows(f)):
            if k >= 5 * seconds:
                break
            if q["frame"] != 12 * k:
                raise ValueError("Incomplete source chronology")
            if k % 50 == 0:
                require_headroom()
                if footprint(os.getpid()) > 4 * 1024**3:
                    raise MemoryError("Camera collection exceeded four GiB")
            if bool(mask[k]) if event_windows else photographed(k):
                warm += 1
                rgb, bus = observe(page)
                if not equal_bus(bus, q["bus"]):
                    raise ValueError(f"Onboard source changed at {k}")
                policy.model.image = None
                command, _, _, row = policy.decide(rgb, bus)
                raw.update(rgb)
                optical = {}
                if observed_expansion:
                    ob = row["observation"]
                    sweep = silhouettes.update(
                        ob["surround"]["tracks"], ob["vehicle"], k / 5
                    )
                    optical = observed_expansion.update(
                        ob["surround"]["tracks"], ob["vehicle"], k / 5
                    )

                # Supervision is computed only after the observation, menu and history exist.
                ds = supervise(row, q["evaluator"])
                err, name = ds[0]
                fx, fz = q["evaluator"]["future3"][:2]
                px, pz = row["modelInput"]["feasiblePaths"][name]["inThreeSecondsM"]
                active = k < warm or warm > 20
                if envelope and active and k % 3 == 0:
                    measurement = record_envelope(q, arc, row, rgb, command)
                    if measurement is not None:
                        measurement["sweptNearEdges"] = {
                            str(a["id"]): feat
                            for a in row["roadScene"]["actors"]
                            if a["id"] in sweep
                            and (feat := sweep_features(sweep[a["id"]], a)) is not None
                        }
                        measurement["windshieldExpansion"] = {
                            str(key): xx for key, xx in optical.items()
                        }
                        # Only sensor estimates are kept here. Absolute actor measurements have
                        # a separate, hash-checked evaluator file which is never a policy input.
                        measurement["blockedMotion"] = [
                            {
                                k: p.get(k)
                                for k in (
                                    "name",
                                    "conflict",
                                    "timed",
                                    "path",
                                    "targetMps",
                                )
                            }
                            for p in row["roadScene"]["plans"]
                            if p.get("conflict")
                            and not p["allowed"]
                            and p["name"]
                            in ("follow", "proceed", "creep", "slow_for_traffic")
                        ]
                        ids = {
                            p["conflict"]["actor"] for p in measurement["blockedMotion"]
                        }
                        tracks = {
                            t["id"]: t
                            for t in ob["surround"]["tracks"]
                            if t["id"] in ids
                        }
                        measurement["conflictingWindshields"] = {
                            str(tid): {
                                "track": track,
                                "images": [
                                    [round(k / 5 - time, 3), boxes]
                                    for time, _, _, boxes in (
                                        policy.harness.surround.tracks.get(tid, {}).get(
                                            "windshield"
                                        )
                                        or ()
                                    )
                                ],
                            }
                            for tid, track in tracks.items()
                        }
                        if policy.model.image is not None:
                            im = policy.model.image
                            pixels = hashlib.sha256(im.tobytes()).hexdigest()
                            if pixels != row["modelViewSHA256"]:
                                raise ValueError(
                                    "Changed motion-envelope decision image"
                                )
                            path = output / f"{q['frame']:07}.png"
                            if not path.exists():
                                im.save(path)
                            measurement["decision"] = {
                                "query": row["modelQuery"],
                                "pixels": pixels,
                                "image": str(path.relative_to(corpus)),
                            }
                        envelopes.write(json.dumps(measurement) + "\n")
                        stats["motion envelopes"] += 1
                stats["photos"] += 1
                stats["moving"] += fz > 6
                stats["representableMoving"] += (
                    fz > 6
                    and abs(px - fx) <= 0.65
                    and abs(pz - fz) <= max(1.25, 0.14 * fz)
                )
                if (
                    active
                    and policy.model.image is not None
                    and len(ds) > 1
                    and k - last_saved >= 5
                    and abs(px - fx) <= 0.65
                    and abs(pz - fz) <= max(1.25, 0.14 * fz)
                    and ds[1][0] - err >= max(0.85, 0.12 * max(0.0, fz))
                ):
                    im = policy.model.image
                    pixels = hashlib.sha256(im.tobytes()).hexdigest()
                    if pixels != row["modelViewSHA256"]:
                        raise ValueError("Wrong native montage")
                    path = output / f"{k * 12:07}.png"
                    im.save(path)
                    record = {
                        "input": {
                            "seed": seed,
                            "section": section(k),
                            "frame": k * 12,
                            "menu": list(row["modelInput"]["feasiblePaths"]),
                            "state": row["modelInput"],
                            "query": row["modelQuery"],
                            "image": str(path.relative_to(corpus)),
                            "pixels": pixels,
                        },
                        "target": {
                            "label": name,
                            "teacherEndpoint": [fx, fz],
                            "endpointErrorM": err,
                            "secondErrorM": ds[1][0],
                            "future1": q["evaluator"]["future1"],
                        },
                        "audit": {
                            "camera": hashlib.sha256(rgb).hexdigest(),
                            "sourceFrame": q["frame"],
                            "odom": q["odo"],
                        },
                    }
                    sink.write(json.dumps(record) + "\n")
                    last_saved = k
                    stats["label " + name] += 1
                if (
                    control_targets
                    and active
                    and policy.model.image is not None
                    and k - last_control >= 5
                ):
                    measured = control_target(row, q["command"], arc, command)
                    if measured:
                        im = policy.model.image
                        pixels = hashlib.sha256(im.tobytes()).hexdigest()
                        if pixels != row["modelViewSHA256"]:
                            raise ValueError("Wrong actuator decision image")
                        dest = output / f"{k * 12:07}.png"
                        if not dest.exists():
                            im.save(dest)
                        case = {
                            "input": {
                                "seed": seed,
                                "section": section(k),
                                "frame": q["frame"],
                                "menu": list(row["modelInput"]["feasiblePaths"]),
                                "state": row["modelInput"],
                                "query": row["modelQuery"],
                                "pixels": pixels,
                                "image": str(dest.relative_to(corpus)),
                            },
                            "target": measured,
                            "audit": {
                                "sourceFrame": q["frame"],
                                "camera": hashlib.sha256(rgb).hexdigest(),
                            },
                        }
                        controls.write(json.dumps(case) + "\n")
                        stats["control preferences"] += 1
                        last_control = k
                if (
                    duration_targets
                    and active
                    and policy.model.image is not None
                    and k - last_duration >= 3
                ):
                    target = duration_target(row, q["command"], arc, command)
                    if pacing_events and not target:
                        for bend, clipped in (
                            (False, True),
                            (True, False),
                            (True, True),
                        ):
                            target = duration_target(
                                row,
                                q["command"],
                                arc,
                                command,
                                measured_bend=bend,
                                preview_limited=clipped,
                            )
                            if target:
                                break
                    if target:
                        im = policy.model.image
                        sha = hashlib.sha256(im.tobytes()).hexdigest()
                        if sha != row["modelViewSHA256"]:
                            raise ValueError("Changed duration supervision image")
                        dest = output / f"{q['frame']:07}.png"
                        if not dest.exists():
                            im.save(dest)
                        item = {
                            "input": {
                                "seed": seed,
                                "section": section(k),
                                "frame": q["frame"],
                                "menu": list(row["modelInput"]["feasiblePaths"]),
                                "state": row["modelInput"],
                                "query": row["modelQuery"],
                                "pixels": sha,
                                "image": str(dest.relative_to(corpus)),
                            },
                            "target": target,
                            "audit": {
                                "sourceFrame": q["frame"],
                                "camera": hashlib.sha256(rgb).hexdigest(),
                            },
                        }
                        duration.write(json.dumps(item) + "\n")
                        last_duration = k
                        stats["duration preferences"] += 1
                if active and policy.model.image is not None and k - last_motion >= 5:
                    label = teach(row, arc)
                    if label is not None:
                        im = policy.model.image
                        pixels = hashlib.sha256(im.tobytes()).hexdigest()
                        if pixels != row["modelViewSHA256"]:
                            raise ValueError("Wrong native motion image")
                        path = output / f"{k * 12:07}.png"
                        if not path.exists():
                            im.save(path)
                        sample = {
                            "input": {
                                "seed": seed,
                                "section": section(k),
                                "frame": 12 * k,
                                "menu": list(row["modelInput"]["feasiblePaths"]),
                                "state": row["modelInput"],
                                "query": row["modelQuery"],
                                "image": str(path.relative_to(corpus)),
                                "pixels": pixels,
                            },
                            "target": label,
                            "audit": {
                                "sourceFrame": q["frame"],
                                "camera": hashlib.sha256(rgb).hexdigest(),
                            },
                        }
                        motion.write(json.dumps(sample) + "\n")
                        stats["directional " + label["direction"]] += 1
                        last_motion = k
                if active and event_windows:
                    paths = row["modelInput"]["feasiblePaths"]
                    stats["lane offered"] += any(
                        p.get("observedTraffic") for p in paths.values()
                    )
                    stats["indicator"] += indicators[k] != "off"
                    if policy.model.image is not None and k - last_lane >= 5:
                        y = measured_lane_choice(row, arc, indicators[k : k + 15])
                        if y is not None:
                            im = policy.model.image
                            pixels = hashlib.sha256(im.tobytes()).hexdigest()
                            if pixels != row["modelViewSHA256"]:
                                raise ValueError("Wrong native lane montage")
                            path = output / f"{k * 12:07}.png"
                            if not path.exists():
                                im.save(path)
                            lanes.write(
                                json.dumps(
                                    {
                                        "input": {
                                            "seed": seed,
                                            "section": section(k),
                                            "frame": k * 12,
                                            "menu": list(paths),
                                            "state": row["modelInput"],
                                            "query": row["modelQuery"],
                                            "image": str(path.relative_to(corpus)),
                                            "pixels": pixels,
                                        },
                                        "target": y,
                                        "audit": {
                                            "camera": hashlib.sha256(rgb).hexdigest(),
                                            "sourceFrame": q["frame"],
                                        },
                                    }
                                )
                                + "\n"
                            )
                            stats["lane " + y["choice"]] += 1
                            last_lane = k
                if event_windows:
                    record_intent(
                        future_lane,
                        k,
                        active,
                        row,
                        policy.model.image,
                        output,
                        corpus,
                        intents,
                        stats,
                        seed,
                    )
                memory = synchronize(policy, row, q["command"], memory)
            else:
                h = policy.harness
                state = page.evaluate("rec.takeTrainingInstruments()")
                if not equal_bus(state, q["bus"]):
                    raise ValueError(f"Skipped motion has different instruments at {k}")
                for b in state:
                    h.route.integrate(b)
                    h.time += 1 / 60
                h.route.observe(state[-1]["wheelSpeedMps"])
                warm = 0
                if (
                    mask is not None
                    and k + 1 < len(mask)
                    and mask[k + 1]
                    or mask is None
                    and k % 450 == 449
                ):
                    policy.intent.active = {}
                    policy.recent_context = []
                    memory = None, 0
            if q["source"] is not None:
                state = page.evaluate("rec.trialState()")
                current = state["traffic"]["actors"]
                source = q["source"]
                if (
                    abs(state["remainingM"] - q["remaining"]) > 0.001
                    or len(current) != len(source)
                    or any(
                        a["actorId"] != b["actorId"]
                        or a["kind"] != b["kind"]
                        or math.dist(a["center"], b["center"]) > 2e-6
                        for a, b in zip(current, source, strict=True)
                    )
                ):
                    raise ValueError(f"Traffic witness changed at {k}")
            action = q["command"]
            policy.model.indicator = action.get("indicator", "off")
            after = drive(page, action)
            if any(after["incidents"]):
                raise ValueError("Unsafe physical demonstration")
            n += 1
            if n % 450 == 0:
                print(seed, n, dict(stats), flush=True)
    if n != 5 * seconds:
        raise ValueError("Incomplete timed source")
    (output / "labels.partial").replace(output / "labels.jsonl")
    (output / "motion.partial").replace(output / "motion.jsonl")
    if control_targets:
        (output / "controls.partial").replace(output / "controls.jsonl")
    else:
        (output / "controls.partial").unlink()
    if duration_targets:
        (output / "duration.partial").replace(output / "duration.jsonl")
    else:
        (output / "duration.partial").unlink()
    (output / "intent.partial").replace(output / "intent.jsonl")
    (output / "lanes.partial").replace(output / "lanes.jsonl")
    if envelope:
        (output / "envelope.partial").replace(output / "envelope.jsonl")
    else:
        (output / "envelope.partial").unlink()
    stats["ticks"] = n
    (output / "summary.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "teacherOnly": True,
                "stats": stats,
                "sourceTapeSHA256": digest,
                "cameraEvidenceSHA256": raw.hexdigest(),
                "sampling": "full-commute-pedal-transitions-v1"
                if pacing_events
                else "stratified-onboard-events-v1"
                if focused
                else "onboard-event-windows-v1"
                if event_windows
                else "chronological-onboard-v1",
                "coverage": window_plan,
                "goalSeedExcluded": True,
                "measuredControlPreferences": control_targets,
                "measuredDurationPreferences": duration_targets,
                "measuredMotionEnvelope": envelope,
                "seconds": seconds,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--envelope", action="store_true")
    p.add_argument("--pacing-events", action="store_true")
    p.add_argument("--focused", action="store_true")
    p.add_argument("--duration-targets", action="store_true")
    p.add_argument("--control-targets", action="store_true")
    p.add_argument("--event-windows", action="store_true")
    args = p.parse_args()
    with claim_shard(args) as reused:
        if reused:
            raise SystemExit(0)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
            try:
                page = browser.new_page(viewport={"width": 1600, "height": 900})
                page.route(
                    "**/logged-drive",
                    lambda r: r.fulfill(
                        content_type="text/html", body="<canvas></canvas>"
                    ),
                )
                page.goto(args.url.rstrip("/") + "/logged-drive")
                page.evaluate(
                    """async s=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed:s})}""",
                    args.seed,
                )
                run(
                    page,
                    args.corpus,
                    args.seed,
                    args.seconds,
                    args.event_windows,
                    args.focused,
                    args.control_targets,
                    args.duration_targets,
                    args.envelope,
                    args.pacing_events,
                )
            finally:
                browser.close()
