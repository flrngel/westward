# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mlx-vlm==0.8.1", "pillow>=11", "opencv-python-headless==4.14.0.94", "playwright"]
# [tool.uv]
# exclude-dependencies = ["opencv-python"]
# ///
"""Record the 36-second westbound bridge benchmark with its normal traffic."""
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


def record(output, url):
    output.mkdir(parents=True, exist_ok=False)
    path = snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.safetensors", "*.json", "*.jinja"])
    policy = CameraDriver(load(path)[0])
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page(viewport={"width": 960, "height": 540}, device_scale_factor=1)
            page.route("**/drive-check", lambda route: route.fulfill(content_type="text/html",
                       body='<style>*{margin:0}canvas{width:960px;height:540px}</style><canvas></canvas>'))
            page.goto(url.rstrip("/") + "/drive-check")
            start = page.evaluate("""async ids => {
                const {startBurnsideDrive} = await import('/scripts/record-burnside-drive.js');
                const {start, observe, advance, operatorMap} = await startBurnsideDrive(document.querySelector('canvas'), ids);
                window.observe = observe;
                window.advance = advance;
                window.operatorMap = operatorMap;
                return start;
            }""", list(CAMERAS))
            (output / "start.json").write_text(json.dumps(start))
            state = start["start"]
            with (output / "decisions.jsonl").open("w") as decisions, (output / "frames.jsonl").open("w") as frames:
                while state["frame"] < 2160 and not state["disabled"] and not state["arrived"]:
                    frame = state["frame"]
                    cameras = {name: base64.b64decode(data) for name, data in page.evaluate("window.observe()").items()}
                    action, decision = policy.decide(cameras, state["time"])
                    (output / f"{frame:05d}-map.png").write_bytes(base64.b64decode(page.evaluate("window.operatorMap()")))
                    for name in CAMERAS[1:]:
                        (output / f"{frame:05d}-{name}.jpg").write_bytes(cameras[name])
                    for shot in page.evaluate("action => window.advance(action)", action):
                        state = shot["op"]
                        (output / f"{state['frame']:05d}.jpg").write_bytes(base64.b64decode(shot["image"]))
                        frames.write(json.dumps(dict(decisionFrame=frame, **state)) + "\n")
                    row = dict(episodeId=start["episode"], frame=frame, acceptedThrough=state["frame"],
                               command=action, decision=decision, operator=state)
                    decisions.write(json.dumps(row) + "\n")
            print(json.dumps(state))
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New recording directory")
    parser.add_argument("--url", default="http://127.0.0.1:5173", help="Local npm run dev URL")
    args = parser.parse_args()
    record(args.output, args.url)
