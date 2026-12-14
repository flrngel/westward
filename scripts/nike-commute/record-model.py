# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mlx-vlm==0.8.1", "pillow>=11", "playwright", "opencv-python-headless==4.14.0.94", "onnxruntime>=1.20,<2"]
# [tool.uv]
# exclude-dependencies = ["opencv-python"]
# ///
"""Record a closed-loop, onboard-sensor D1-2B drive to a new MP4 and its matching evidence files."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

from playwright.sync_api import Error as PlaywrightError, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.memory_pressure import FOOTPRINT_LIMIT, footprint, pressure_reason


def record(output, url, history=(), pressure_flag=None, branch=None, start_frame=0, seconds=None,
           episode_limit_seconds=4200, checkpoint=None, initial_alternative=None, seed=None, route_start_m=None,
           decision_input_schema="road", complete_episode=False, pace_screen=None):
    screen = None
    if pace_screen:
        from pace_screen import PaceScreen, REASON
        if complete_episode or branch or initial_alternative or route_start_m or start_frame or seconds is not None:
            raise ValueError("Use pace screening only for whole-route training attempts")
        screen = PaceScreen(pace_screen, episode_limit_seconds)
    if (branch and history) or (start_frame and not branch) or (seconds is not None and seconds <= 0):
        raise ValueError("Invalid evaluation range")
    if initial_alternative and history:
        raise ValueError("Paired interventions must start a new recording")
    if episode_limit_seconds <= 0:
        raise ValueError("Episode time limit must be positive")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Choose an .mp4 filename")
    log_path = output.with_suffix(".jsonl")
    inputs_path = output.with_suffix(".inputs.zip")
    result_path = output.with_suffix(".result.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    if any(p.exists() for p in (output, log_path, inputs_path, result_path)):
        raise FileExistsError("Choose a new recording filename")

    version = json.loads((Path(__file__).resolve().parents[2] / "package.json").read_text())["version"]
    next_sample = 0.0

    def memory_stop():
        nonlocal next_sample
        pressure = pressure_reason()
        if pressure:
            return pressure
        if pressure_flag:
            if pressure_flag.exists():
                return "Recorder memory budget reached"
        elif sys.platform == "darwin" and time.monotonic() >= next_sample:
            # Direct comparison runs have no external supervisor.
            next_sample = time.monotonic() + 1
            if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
                return "Recorder memory budget reached"
        return None

    def check_memory():
        reason = memory_stop()
        if reason:
            print(reason, flush=True)
            raise SystemExit(75)

    check_memory()
    import cv2
    from drivers.local_vision.camera_runtime import camera_runtime
    runtime = camera_runtime()
    from drivers.local_vision.front_objects import DETECTOR, DETECTOR_REVISION
    from drivers.local_vision.direct_policy import SensorPolicy, MODEL, REVISION
    from drivers.local_vision.sensor_harness import SensorHarness
    from drivers.local_vision.road_scene import SURFACE_MODEL, SURFACE_REVISION
    from drive_history import branch_from, evidence_scalar, initial_exposure, remember, restore

    cv2.setNumThreads(3)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/model-film",
                lambda route: route.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            page.goto(url.rstrip("/") + "/model-film")
            playback = 2 if branch is not None else 8
            capture_ticks = 12 if branch is not None else 24
            fps = playback * 60 // capture_ticks
            traffic_density = None
            source = branch or (history[0] if history else None)
            if source:
                previous_run = json.loads(source.with_suffix(".result.json").read_text())
                if previous_run.get("cameraRuntime", {}) != runtime and (
                    "detector" in runtime or "detector" in (previous_run.get("cameraRuntime") or {})
                ):
                    raise ValueError("Cannot change the camera engine during a recording")
                if not branch and previous_run.get("decisionInputSchema", "road") != decision_input_schema:
                    raise ValueError("Cannot change decision inputs while resuming a drive")
                if seed is not None and seed != previous_run["seed"]:
                    raise ValueError("Cannot change the traffic seed when replaying a recording")
                seed = previous_run["seed"]
                if route_start_m is not None and route_start_m != previous_run.get("routeStartM", 0):
                    raise ValueError("Cannot change the route start when replaying")
                route_start_m = previous_run.get("routeStartM", 0)
                with source.with_suffix(".jsonl").open() as previous:
                    first = json.loads(next(previous))
                    # Recordings predating explicit density all used the city preset.
                    traffic_density = first["operator"].get("trafficDensity", "city")
            if screen and route_start_m:
                raise ValueError("Cannot screen a resumed section")
            if seed is None:
                seed = 8421
            if not 0 <= seed <= 0xffffffff:
                raise ValueError("Traffic seed must be an unsigned 32-bit integer")
            itinerary = page.evaluate(
                """async options => {
                const {run} = await import('/scripts/nike-commute/film.js');
                window.rec = await run({modelDrive:true,...options});
                return window.rec.itinerary;
            }""",
                {"captureTicks": capture_ticks, "trafficDensity": traffic_density, "seed": seed, "routeStartM": route_start_m or 0},
            )
            policy_name, policy_revision = MODEL, REVISION
            if checkpoint is not None:
                # Identify actual inference weights even if the directory is renamed.
                digest = hashlib.sha256()
                shards = sorted(checkpoint.glob("*.safetensors"))
                if not shards:
                    raise ValueError(f"No checkpoint weights in {checkpoint}")
                for shard in shards:
                    with shard.open("rb") as stream:
                        digest.update(hashlib.file_digest(stream, "sha256").digest())
                policy_name, policy_revision = checkpoint.name, digest.hexdigest()
            harness = SensorHarness(itinerary)
            exact_alternative = bool(branch and initial_alternative)
            first_frame, hold, recent, planner_state = restore(
                page, harness, [branch] if exact_alternative else history, check_memory, policy_revision,
                stop=start_frame if exact_alternative else None,
            )
            if branch and not exact_alternative:
                first_frame = branch_from(page, harness, branch, start_frame, check_memory)
            check_memory()
            options = {}
            if decision_input_schema != "road":
                options = {
                    "passing_lane_horizon": decision_input_schema == "road-lane-horizon",
                    "checked_upstream_return": decision_input_schema in ("road-checked-return", "road-registered-return"),
                    "registered_rear_divider": decision_input_schema == "road-registered-return",
                }
            policy = SensorPolicy(itinerary, harness=harness, checkpoint=checkpoint, **options)
            archived_exposure = initial_exposure(branch, start_frame) if exact_alternative else None
            replay_camera_sha = None
            policy.initial_alternative = initial_alternative
            policy.queue_hold = hold
            if planner_state:
                policy.restore(planner_state)
            check_memory()
            encode = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "image2pipe",
                "-framerate",
                str(fps),
                "-c:v",
                "mjpeg",
                "-threads",
                "1",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "fast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output),
            ]
            with (
                log_path.open("x", buffering=1) as log,
                ZipFile(inputs_path, "x") as inputs,
                subprocess.Popen(encode, stdin=subprocess.PIPE) as encoder,
            ):
                state = None
                has_video = False
                model_calls = control_ticks = 0
                segment_start = first_frame
                # Only wall time spent on committed controls. Exclude startup,
                # checkpoint restoration, terminal cards and video finalization.
                timing = dict(camera=0., policyWithD1=0., policyWithoutD1=0.,
                              applyAndFilm=0., archiveAndMemory=0.)

                def evaluate(expression, *args):
                    try:
                        return page.evaluate(expression, *args)
                    except PlaywrightError as error:
                        if not has_video or not (
                            page.is_closed() or not browser.is_connected()
                            or error.name == "TargetClosedError" or "Page crashed" in str(error)
                        ):
                            raise
                        return None

                while True:
                    start_wall = time.perf_counter()
                    observation = evaluate("window.rec.observe()")
                    if observation is None:
                        host_stop = reason = "Browser closed before the next camera exposure"
                        break
                    jpeg = base64.b64decode(observation["jpeg"], validate=True)
                    if archived_exposure is not None:
                        replay_camera_sha = hashlib.sha256(jpeg).hexdigest()
                        jpeg, original_samples = archived_exposure
                        if original_samples != observation["samples"]:
                            raise ValueError("Replayed instruments differ at the intervention")
                        archived_exposure = None
                    ready = time.perf_counter()
                    command, label, summary, inference = policy.decide(jpeg, observation["samples"])
                    decided = time.perf_counter()
                    decision = dict(
                        command=command,
                        label=label,
                        summary=summary,
                        sceneImage=base64.b64encode(policy.scene_png).decode("ascii"),
                        scene={
                            k: inference["roadScene"][k]
                            for k in ("road", "location", "junction", "crosswalk", "rule", "signal")
                        },
                        playback=playback,
                        interval=inference["decisionInterval"],
                        preference=inference["roadScene"]["modelPreference"],
                        observationSpeed=inference["modelInput"]["vehicle"]["speedMph"],
                        allowed=[p["name"] for p in inference["roadScene"]["plans"] if p["allowed"]],
                    )
                    shot = evaluate("p => window.rec.advance(p)", decision)
                    if shot is None:
                        # Nothing from this interval reached the archive. The
                        # session supervisor resumes at the last applied receipt.
                        host_stop = reason = "Browser closed before the next applied control receipt"
                        break
                    applied = time.perf_counter()
                    state = shot["info"]
                    control_ticks += 1
                    model_calls += inference["decisionInterval"]["modelCalled"]
                    if any(state["actualCommand"][key] != value for key, value in command.items()):
                        raise RuntimeError("The simulator applied different controls to this interval")
                    inputs.writestr(f"{first_frame:07}.jpg", jpeg)
                    if "jpeg" in shot:
                        encoder.stdin.write(base64.b64decode(shot["jpeg"]))
                        has_video = True
                    log.write(
                        json.dumps(
                            dict(
                                model=policy_name,
                                revision=policy_revision,
                                observationFrame=first_frame,
                                inputSHA256=hashlib.sha256(jpeg).hexdigest(),
                                samples=observation["samples"],
                                **inference,
                                command=command,
                                operator=state,
                                **({"operatorReference": shot["reference"]} if shot.get("reference") else {}),
                            ),
                            default=evidence_scalar,
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    first_frame = state["frame"]
                    remember(recent, state)
                    host_stop = memory_stop()
                    timing["camera"] += ready - start_wall
                    phase = "policyWithD1" if inference["decisionInterval"]["modelCalled"] else "policyWithoutD1"
                    timing[phase] += decided - ready
                    timing["applyAndFilm"] += applied - decided
                    timing["archiveAndMemory"] += time.perf_counter() - applied
                    reason = host_stop
                    if state["atGoal"]:
                        reason = "Nike entrance reached"
                    elif state["disabled"]:
                        reason = "vehicle disabled"
                    elif state["contacts"]["peopleHit"]:
                        reason = "Contact with a pedestrian or cyclist"
                    elif state["collisions"]:
                        reason = "Contact with a vehicle or solid obstacle"
                    elif screen and screen.observe(state):
                        reason = REASON
                    elif not complete_episode and not screen and state["simSeconds"] - recent[0][0] >= 90 and state["odometerM"] - recent[0][1] < 2:
                        reason = "Less than 2 m traveled in 90 seconds"
                    elif state["frame"] >= 60 * episode_limit_seconds:
                        reason = "episode time limit"
                    if not reason and seconds is not None and first_frame - start_frame >= seconds * 60:
                        reason = "Evaluation window complete"
                    if first_frame % 120 == 0 or reason:
                        print(
                            first_frame,
                            label,
                            round(state["odometerM"], 1),
                            state["motion"],
                            state["collisions"],
                            round(state["speedMph"], 1),
                            reason or "",
                            flush=True,
                        )
                    if reason:
                        if reason != host_stop:
                            last = page.evaluate("([p, why]) => window.rec.end(p, why)", [decision, reason])
                            still = base64.b64decode(last)
                            for _ in range(2 * fps):
                                encoder.stdin.write(still)
                        break
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError("Video encoding failed")
                result_path.write_text(
                    json.dumps(
                        dict(
                            simulatorVersion=version,
                            trafficDensity=state["trafficDensity"],
                            startFrame=start_frame,
                            branchedFrom=os.path.relpath(branch.resolve(), output.resolve().parent) if branch else None,
                            exactCounterfactual=exact_alternative,
                            rerenderedFirstCameraSHA256=replay_camera_sha,
                            seed=state["trafficSeed"],
                            routeIndex=2,
                            routeStartM=state.get("routeStartM", 0),
                            policy=policy_name,
                            policyRevision=policy_revision,
                            decisionInputSchema=decision_input_schema,
                            cameraRuntime=runtime,
                            stopOnStall=not complete_episode and not screen,
                            **({"paceScreen": screen.summary(), "screenedOut": bool(screen.missed)} if screen else {}),
                            detector=DETECTOR,
                            detectorRevision=DETECTOR_REVISION,
                            roadSurfaceModel=SURFACE_MODEL,
                            roadSurfaceRevision=SURFACE_REVISION,
                            instrumentHz=60,
                            controlHz=5,
                            decisionHz=5,  # Upper bound for backward-compatible consumers.
                            modelCadence="event-triggered",
                            controlTicks=control_ticks,
                            controlWallSeconds=timing,
                            modelCalls=model_calls,
                            effectiveModelHz=60*model_calls/max(1, state["frame"]-segment_start),
                            initialAlternative=initial_alternative,
                            playbackSpeed=playback,
                            episodeLimitSeconds=episode_limit_seconds,
                            reason=reason,
                            paused=bool(host_stop and reason == host_stop),
                            final=state,
                        ),
                        indent=2,
                    )
                )
        finally:
            browser.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--camera-runtime"]:
        from drivers.local_vision.camera_runtime import camera_runtime
        print(json.dumps(camera_runtime(),sort_keys=True))
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:5173")
    parser.add_argument("--resume-from", type=Path, action="append", default=[])
    parser.add_argument("--pressure-flag", type=Path)
    parser.add_argument("--branch-from", type=Path)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--episode-limit-seconds", type=int, default=4200,
                        help="Maximum simulated seconds since departure (default: 4200)")
    parser.add_argument("--checkpoint", type=Path, help="Local MLX D1 checkpoint")
    parser.add_argument("--initial-alternative", help="Offline comparison: intervene on the first feasible maneuver")
    parser.add_argument("--seed", type=int, help="Traffic seed; inherited when replaying")
    parser.add_argument("--route-start-m", type=float, help="Start a fresh section on the original route")
    parser.add_argument("--decision-input-schema", choices=("road","road-lane-horizon","road-checked-return","road-registered-return"), default="road")
    parser.add_argument("--complete-episode", action="store_true", help="Measure the full time window through stationary traffic.")
    parser.add_argument("--pace-screen", type=Path, help="Stop unlikely training attempts using independent split clocks")
    args = parser.parse_args()
    record(
        args.output,
        args.url,
        args.resume_from,
        args.pressure_flag,
        args.branch_from,
        args.start_frame,
        args.seconds,
        args.episode_limit_seconds,
        args.checkpoint,
        args.initial_alternative,
        args.seed,
        args.route_start_m,
        args.decision_input_schema,
        args.complete_episode,
        args.pace_screen,
    )
