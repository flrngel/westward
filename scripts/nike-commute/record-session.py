"""Run the local recorder in releasable processes and join the verified drive segments."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.memory_pressure import FOOTPRINT_LIMIT, footprint, pressure_reason


def video_options(cards):
    """Omit only intermediate two-second training end cards when continuing a drive."""
    if not cards:
        return ["-c", "copy"]
    reject = "+".join(f"between(n\\,{start}\\,{end - 1})" for start, end in cards)
    return [
        "-vf", f"select=not({reject}),setpts=N/FRAME_RATE/TB",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-threads", "2",
    ]


def join(parts, output, work, result):
    # Older receipts did not fingerprint the loaded camera extension.
    environments = [json.loads(part.with_suffix(".result.json").read_text()).get("cameraRuntime")
                    for part in parts]
    identified = [item for item in environments if item is not None]
    if any(item != identified[0] for item in identified):
        raise ValueError("Recording segments used different OpenCV camera binaries")
    if identified and len(identified) != len(parts):
        result["cameraRuntimeVerifiedAcrossSegments"] = False
    elif identified:
        result["cameraRuntimeVerifiedAcrossSegments"] = True
    joined = work / "joined.mp4"
    listing = work / "concat.txt"
    videos = []
    frames = 0
    cards = []
    expected = model_calls = ticks = 0
    timings = []
    with (
        joined.with_suffix(".jsonl").open("w") as log,
        ZipFile(joined.with_suffix(".inputs.zip"), "w") as inputs,
    ):
        for part in parts:
            meta = json.loads(part.with_suffix(".result.json").read_text())
            timings.append(meta.get("controlWallSeconds"))
            with (
                part.with_suffix(".jsonl").open() as source,
                ZipFile(part.with_suffix(".inputs.zip")) as archive,
            ):
                for line in source:
                    row = json.loads(line)
                    if row["observationFrame"] != expected:
                        raise RuntimeError("Recording segments are discontinuous")
                    name = f"{expected:07}.jpg"
                    jpeg = archive.read(name)
                    if hashlib.sha256(jpeg).hexdigest() != row["inputSHA256"]:
                        raise RuntimeError(f"Corrupt observation at frame {expected}")
                    inputs.writestr(name, jpeg)
                    log.write(line)
                    ticks += 1
                    model_calls += row.get("decisionInterval", {}).get("modelCalled", bool(row["answers"]))
                    expected = row["operator"]["frame"]
            stream = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames,r_frame_rate",
                    "-of",
                    "json",
                    str(part),
                ],
                text=True,
            ).strip()
            for video in json.loads(stream)["streams"]:
                count = int(video.get("nb_frames", 0))
                if not count:
                    continue
                frames += count
                interim = meta.get("screenedOut") or meta.get("reason") == "episode time limit"
                if part != parts[-1] and interim and not meta["paused"]:
                    # The last still summarizes the completed prefix.
                    num, den = map(int, video["r_frame_rate"].split("/"))
                    if num % den or count < 2 * (num // den):
                        raise ValueError("Invalid prefix video duration")
                    cards.append((frames - 2 * (num // den), frames))
                videos.append("file '" + str(part.resolve()).replace("'", "'\\''") + "'")
    result.update(modelCalls=model_calls, controlTicks=ticks, effectiveModelHz=60*model_calls/max(1, expected))
    if all(timings):
        result["controlWallSeconds"] = {k: sum(t[k] for t in timings) for k in timings[0]}
    else:
        # Older segments have no clocks. A partial total would be misleading.
        result.pop("controlWallSeconds", None)
    if expected != result["final"]["frame"]:
        raise RuntimeError("Final video and control log have different end frames")
    listing.write_text("\n".join(videos) + "\n")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-map",
            "0:v:0",
            *video_options(cards),
            "-movflags",
            "+faststart",
            str(joined),
        ],
        check=True,
    )
    joined.with_suffix(".result.json").write_text(json.dumps(result, indent=2))
    for suffix in (".jsonl", ".inputs.zip", ".result.json", ".mp4"):
        joined.with_suffix(suffix).replace(output.with_suffix(suffix))


def extend_timeout(previous, limit, complete):
    """A later measurement may extend an intact run. Never replace its deadline result."""
    if not complete or not limit or previous.get("reason") != "episode time limit":
        return False
    last = previous["final"]
    prior_limit = previous["episodeLimitSeconds"]
    return (
        previous["episodeComplete"] and not previous["paused"]
        and not (previous["startFrame"] or previous.get("routeStartM")
                 or previous.get("branchedFrom") or previous.get("initialAlternative")
                 or previous.get("screenedOut") or previous.get("exactCounterfactual"))
        and 0 < prior_limit < limit and last["frame"] == 60 * prior_limit
        and last["motion"] == "road"
        and not (last["disabled"] or last["atGoal"] or last["collisions"]
                 or last["contacts"]["contacts"] or last["contacts"]["peopleHit"])
    )


def recorder_command():
    script = str(Path(__file__).with_name("record-model.py"))
    uv = ["uv","run","--exact","--python","3.12"]
    if os.environ.get("WESTWARD_CAMERA_ENGINE", "opencv") == "mlx-fp32":
        uv.extend(["--with","onnx==1.23.2"])
    probe = subprocess.run([*uv,script,"--camera-runtime"],capture_output=True,text=True)
    if probe.returncode:
        # An older environment can contain both wheels. Removing the extra wheel
        # may also remove the native file owned by the retained distribution.
        subprocess.run([*uv,"--reinstall-package","opencv-python-headless",script,"--camera-runtime"],check=True)
    return [*uv,script]


def record(output, url, source, checkpoint=None, seed=None, route_start_m=None, episode_limit_seconds=None,
           decision_input_schema="road", complete_episode=False, worker_python=None, pace_screen=None):
    if output.suffix != ".mp4" or any(
        output.with_suffix(s).exists() for s in (".mp4", ".jsonl", ".inputs.zip", ".result.json")
    ):
        raise ValueError("Choose an unused .mp4 filename")
    extension = None
    if source:
        source = source.resolve()
        previous = json.loads(source.with_suffix(".result.json").read_text())
        if extend_timeout(previous, episode_limit_seconds, complete_episode):
            extension = {
                "deadlineSeconds": previous["episodeLimitSeconds"],
                "reason": previous["reason"],
                "receiptSHA256": hashlib.sha256(source.with_suffix(".result.json").read_bytes()).hexdigest(),
            }
        elif not (previous.get("episodeComplete") is False or previous.get("paused")):
            raise ValueError("Resume requires an interruption or a longer complete episode after timeout")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = output.with_suffix(".parts")
    session = {"output": str(output.resolve()), "source": str(source) if source else None}
    session.update(decisionInputSchema=decision_input_schema, completeEpisode=complete_episode, workerPython=worker_python)
    if extension:
        session["extendedTimeout"] = extension
    if pace_screen:
        if complete_episode or route_start_m or not episode_limit_seconds:
            raise ValueError("A training pace screen requires a route origin and an explicit deadline")
        session["paceScreenSHA256"] = hashlib.sha256(pace_screen.read_bytes()).hexdigest()
    if checkpoint:
        session["checkpoint"] = str(checkpoint.resolve())
    if seed is not None:
        session["seed"] = seed
    if route_start_m is not None:
        session["routeStartM"] = route_start_m
    if episode_limit_seconds is not None:
        if episode_limit_seconds <= 0:
            raise ValueError("Episode limit must be positive")
        session["episodeLimitSeconds"] = episode_limit_seconds
    marker = work / "session.json"
    if work.exists():
        if not marker.is_file() or json.loads(marker.read_text()) != session:
            raise ValueError(f"Existing segment directory belongs to a different recording: {work}")
    else:
        work.mkdir()
        marker.write_text(json.dumps(session))
    parts = [source] if source else []
    runner = [worker_python, str(Path(__file__).with_name("record-model.py"))] if worker_python else recorder_command()
    prefix_length = len(parts)
    # Completed segments survive even a supervisor restart.
    for receipt in sorted(work.glob("part-*.result.json")):
        parts.append(receipt.with_suffix("").with_suffix(".mp4"))
    checkpoints = len(parts) - prefix_length
    if checkpoints:
        result = json.loads(parts[-1].with_suffix(".result.json").read_text())
    else:
        result = None
    peak = (result or {}).get("peakWorkerFootprintBytes") or 0
    while result is None or result["paused"]:
        while pressure_reason():
            print("Waiting with the recorder unloaded for normal host memory pressure", flush=True)
            time.sleep(15)
        part = work / f"part-{checkpoints:05}.mp4"
        # A terminated encoder may leave files without a completed receipt. Keep
        # those bytes for diagnosis and restart from the last committed interval.
        partial = [path for path in work.glob(f"{part.stem}.*") if path.is_file()]
        if partial:
            retired = work / f"incomplete-{part.stem}-{time.time_ns()}"
            retired.mkdir()
            for path in partial:
                path.rename(retired / path.name)
        flag = work / "release-memory"
        flag.unlink(missing_ok=True)
        cmd = [
            *runner,
            str(part),
            "--url",
            url,
            "--pressure-flag",
            str(flag),
        ]
        cmd.extend(["--decision-input-schema", decision_input_schema])
        if complete_episode:
            cmd.append("--complete-episode")
        if pace_screen:
            if hashlib.sha256(pace_screen.read_bytes()).hexdigest() != session["paceScreenSHA256"]:
                raise ValueError("Changed pace screen during recording")
            cmd.extend(["--pace-screen", str(pace_screen.resolve())])
        if episode_limit_seconds is not None:
            cmd.extend(["--episode-limit-seconds", str(episode_limit_seconds)])
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        if route_start_m is not None:
            cmd.extend(["--route-start-m", str(route_start_m)])
        if checkpoint:
            cmd.extend(["--checkpoint", str(checkpoint.resolve())])
        for item in parts:
            cmd.extend(["--resume-from", str(item)])
        with subprocess.Popen(cmd) as proc:
            try:
                while proc.poll() is None:
                    used = footprint(proc.pid) if sys.platform == "darwin" else 0
                    peak = max(peak, used)
                    reason = pressure_reason()
                    if reason or used >= FOOTPRINT_LIMIT:
                        if not flag.exists():
                            flag.touch()
                            print(reason or "Recorder reached its physical memory budget", flush=True)
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
            except BaseException:
                proc.terminate()
                raise
        if proc.returncode == 75 or (proc.returncode and flag.exists() and not part.exists()):
            time.sleep(15)
            continue
        if proc.returncode:
            raise RuntimeError(f"Recorder exited with {proc.returncode}; evidence retained in {work}")
        result = json.loads(part.with_suffix(".result.json").read_text())
        result["peakWorkerFootprintBytes"] = peak or None
        part.with_suffix(".result.json").write_text(json.dumps(result, indent=2))
        parts.append(part)
        checkpoints += 1
        if result["paused"]:
            print("Checkpoint saved; inference and browser released", flush=True)
            time.sleep(15)
    result.update(
        episodeComplete=not result.get("screenedOut", False),
        resumedFromFrame=previous["final"]["frame"] if source else 0,
        segments=checkpoints,
        peakWorkerFootprintBytes=peak or None,
    )
    if extension:
        result["extendedTimeout"] = extension
        result["peakWorkerFootprintBytes"] = max(peak, previous.get("peakWorkerFootprintBytes") or 0) or None
    join(parts, output, work, result)
    shutil.rmtree(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--route-start-m", type=float)
    parser.add_argument("--episode-limit-seconds", type=int, help="Simulation deadline from departure")
    parser.add_argument("--decision-input-schema", choices=("road","road-lane-horizon","road-checked-return","road-registered-return"), default="road")
    parser.add_argument("--complete-episode", action="store_true")
    parser.add_argument("--worker-python", help="Use the same tested camera environment as the paired checks.")
    parser.add_argument("--pace-screen", type=Path, help="Use a resumable training screen instead of a full evaluation")
    args = parser.parse_args()
    record(args.output.resolve(), args.url, args.resume_from, args.checkpoint, args.seed, args.route_start_m, args.episode_limit_seconds,
           args.decision_input_schema,args.complete_episode,args.worker_python,args.pace_screen)
