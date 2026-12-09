# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mlx-vlm==0.8.1", "pillow>=11", "opencv-python-headless==4.14.0.94", "playwright"]
# [tool.uv]
# exclude-dependencies = ["opencv-python"]
# ///
"""Regression: stop for a pedestrian who pauses in the lane and resume after clearance."""
import argparse
import base64
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from mlx_vlm import load
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drivers.local_vision.camera_driver import CAMERAS, MODEL, REVISION, CameraDriver


def run(url):
    policy = CameraDriver(load(snapshot_download(MODEL, revision=REVISION,
                          allow_patterns=["*.safetensors", "*.json", "*.jinja"]))[0])
    scenario = dict(seed=8421, width=640, origin="burnside", destination="nike",
                    quality="studio", weather="clear", density="empty", cameras=CAMERAS, maxTicks=720)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page()
            page.route("**/crossing-check", lambda route: route.fulfill(
                content_type="text/html", body='<canvas style="width:640px;height:360px"></canvas>'))
            page.goto(url.rstrip("/") + "/crossing-check")
            row = page.evaluate("""async scenario => {
                const {startCrossing}=await import('/scripts/paused-crossing.js');
                const {first,step}=await startCrossing(document.querySelector('canvas'),scenario);
                window.advance=step;return first;
            }""", scenario)
            stopped_at = None
            waiting_speeds = []
            while not (row["terminated"] or row["truncated"]):
                cameras = {k: base64.b64decode(v.split(",", 1)[1]) for k, v in row["cameras"].items()}
                action, _ = policy.decide(cameras, row["time"])
                row = page.evaluate("request=>window.advance(request)", dict(episodeId=row["episodeId"],
                                    expectedFrame=row["frame"], action=action, ticks=12))
                if 120 <= row["frame"] <= 360:
                    waiting_speeds.append(abs(row["info"]["speedMps"]))
                    if stopped_at is None:
                        stopped_at = row["info"]["odometerM"]
            info = row["info"]
            if not waiting_speeds or max(waiting_speeds) > .1 or info["peopleHit"] or info["collisions"]:
                raise RuntimeError("The driver failed to keep the occupied lane clear")
            if info["odometerM"] - stopped_at < 3 or info["speedMps"] <= .5:
                raise RuntimeError("The driver failed to resume after the pedestrian cleared")
            print(json.dumps({k: info[k] for k in ("peopleHit", "collisions", "odometerM", "speedMps")}))
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5173", help="Local npm run dev URL")
    run(parser.parse_args().url)
