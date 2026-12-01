# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mlx-vlm==0.8.1", "pillow>=11", "playwright", "opencv-python-headless>=4.8,<5"]
# ///
"""Record a closed-loop, onboard-sensor D1-2B drive to a new MP4 and its matching evidence files."""

import argparse
import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.memory_pressure import pressure_reason


def record(output, url, history=(), pressure_flag=None):
    if output.suffix.lower() != ".mp4":
        raise ValueError("Choose an .mp4 filename")
    log_path = output.with_suffix(".jsonl")
    inputs_path = output.with_suffix(".inputs.zip")
    result_path = output.with_suffix(".result.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    if any(p.exists() for p in (output, log_path, inputs_path, result_path)):
        raise FileExistsError("Choose a new recording filename")

    def memory_stop():
        return pressure_reason() or (
            "Recorder memory budget reached" if pressure_flag and pressure_flag.exists() else None
        )

    def check_memory():
        reason = memory_stop()
        if reason:
            print(reason, flush=True)
            raise SystemExit(75)

    check_memory()
    import cv2
    from drivers.local_vision.front_objects import DETECTOR, DETECTOR_REVISION
    from drivers.local_vision.direct_policy import SensorPolicy, MODEL, REVISION
    from drivers.local_vision.sensor_harness import SensorHarness
    from drive_history import remember, restore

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
            itinerary = page.evaluate("""async () => {
                const {run} = await import('/scripts/nike-commute/film.js');
                window.rec = await run({modelDrive:true});
                return window.rec.itinerary;
            }""")
            harness = SensorHarness(itinerary)
            first_frame, hold, recent = restore(page, harness, history, check_memory)
            check_memory()
            policy = SensorPolicy(itinerary, harness=harness)
            policy.queue_hold = hold
            check_memory()
            encode = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "image2pipe",
                "-framerate",
                "20",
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
                while True:
                    observation = page.evaluate("window.rec.observe()")
                    jpeg = base64.b64decode(observation["jpeg"], validate=True)
                    command, label, summary, inference = policy.decide(jpeg, observation["samples"])
                    decision = dict(
                        command=command,
                        label=label,
                        summary=summary,
                        surround=inference["modelInput"]["surround"],
                    )
                    shot = page.evaluate("p => window.rec.advance(p)", decision)
                    state = shot["info"]
                    if any(state["actualCommand"][key] != value for key, value in command.items()):
                        raise RuntimeError("The simulator applied different controls to this interval")
                    inputs.writestr(f"{first_frame:07}.jpg", jpeg)
                    if "jpeg" in shot:
                        encoder.stdin.write(base64.b64decode(shot["jpeg"]))
                    log.write(
                        json.dumps(
                            dict(
                                model=MODEL,
                                revision=REVISION,
                                observationFrame=first_frame,
                                inputSHA256=hashlib.sha256(jpeg).hexdigest(),
                                samples=observation["samples"],
                                **inference,
                                command=command,
                                operator=state,
                            )
                        )
                        + "\n"
                    )
                    first_frame = state["frame"]
                    remember(recent, state)
                    host_stop = memory_stop()
                    reason = host_stop
                    if state["atGoal"]:
                        reason = "Nike entrance reached"
                    elif state["disabled"]:
                        reason = "vehicle disabled"
                    elif state["contacts"]["peopleHit"]:
                        reason = "Contact with a pedestrian or cyclist"
                    elif state["collisions"]:
                        reason = "Contact with a vehicle or solid obstacle"
                    elif state["simSeconds"] - recent[0][0] >= 90 and state["odometerM"] - recent[0][1] < 2:
                        reason = "Less than 2 m traveled in 90 seconds"
                    elif state["simSeconds"] >= 4200:
                        reason = "episode time limit"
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
                            for _ in range(40):
                                encoder.stdin.write(still)
                        break
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError("Video encoding failed")
                version = json.loads((Path(__file__).resolve().parents[2] / "package.json").read_text())[
                    "version"
                ]
                result_path.write_text(
                    json.dumps(
                        dict(
                            simulatorVersion=version,
                            seed=8421,
                            routeIndex=2,
                            policy=MODEL,
                            policyRevision=REVISION,
                            detector=DETECTOR,
                            detectorRevision=DETECTOR_REVISION,
                            instrumentHz=60,
                            decisionHz=5,
                            playbackSpeed=8,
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:5173")
    parser.add_argument("--resume-from", type=Path, action="append", default=[])
    parser.add_argument("--pressure-flag", type=Path)
    args = parser.parse_args()
    record(args.output, args.url, args.resume_from, args.pressure_flag)
