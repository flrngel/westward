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
from collections import deque
from pathlib import Path
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.memory_pressure import pressure_reason, require_headroom


def record(output, url):
    if output.suffix.lower() != ".mp4":
        raise ValueError("Choose an .mp4 filename")
    log_path = output.with_suffix(".jsonl")
    inputs_path = output.with_suffix(".inputs.zip")
    result_path = output.with_suffix(".result.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    if any(p.exists() for p in (output, log_path, inputs_path, result_path)):
        raise FileExistsError("Choose a new recording filename")
    require_headroom()
    import cv2
    from drivers.local_vision.front_objects import DETECTOR, DETECTOR_REVISION
    from drivers.local_vision.direct_policy import SensorPolicy, MODEL, REVISION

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
            policy = SensorPolicy(itinerary)
            require_headroom()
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
                recent = deque()
                first_frame = 0
                last_jpeg = None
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
                        last_jpeg = base64.b64decode(shot["jpeg"])
                        encoder.stdin.write(last_jpeg)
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
                    recent.append((state["simSeconds"], state["odometerM"]))
                    while len(recent) > 1 and recent[1][0] <= state["simSeconds"] - 90:
                        recent.popleft()
                    host_stop = pressure_reason()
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
                        if host_stop and last_jpeg is not None:
                            still = last_jpeg
                        else:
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
    args = parser.parse_args()
    record(args.output, args.url)
