# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow>=11", "numpy", "opencv-python-headless>=4.8,<5"]
# ///
"""Render saved independent scene observations with their actual model input and camera estimates."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.inkling.reconstruction_view import BG, LINE, MUTED, PAINT, front_overlay, label, readings, reconstruction_panel
from training.inkling.replay_drive import MANEUVERS


def frame(root, row, outcome):
    state = row["observed"] | row["context"]
    evidence = row["cameraEvidence"]
    canvas = Image.new("RGB", (1600, 732), BG)
    draw = ImageDraw.Draw(canvas)
    kind = row["evaluation"]["hazardKind"]
    title = {"pedestrian": "Pedestrian crossing", "signal": "Traffic signal", "queue": "Stopped lead"}.get(kind, kind)
    label(draw, (24, 19), title, 30, bold=True)
    label(draw, (544, 26), "Halo D1 V5  /  independent street", 19, PAINT, True)
    label(draw, (1286, 27), f"SIM  {row['frame']/60:.1f} s    /    FRAME  {row['frame']:,}", 17, MUTED)
    draw.line((24, 65, 1576, 65), fill=LINE)
    label(draw, (24, 87), "Front main", 26, bold=True)
    with Image.open(root / evidence["front-main"]) as raw:
        front = raw.convert("RGB").resize((754, 424), Image.Resampling.BILINEAR)
    front_overlay(front, state)
    canvas.paste(front, (24, 137))
    readings(canvas, state, (24, 588))
    reconstruction_panel(canvas, state, (799, 85))
    x = 1285
    draw.line((1265, 88, 1265, 700), fill=LINE)
    label(draw, (x, 91), "D1 DECISION", 15, MUTED, True)
    action = row["decision"]
    label(draw, (x, 126), MANEUVERS[ord(action[0])-ord("A")], 32, bold=True)
    label(draw, (x, 176), f"{action}     Steering  {row['command']['steer']:+.2f}", 19)
    label(draw, (x, 219), f"{abs(state['instruments']['wheelSpeedMps'])*2.236936:.1f} mph", 32, bold=True)
    cmd = row["command"]
    label(draw, (x, 274), f"Throttle   {cmd['throttle']:.0%}      Brake   {cmd['brake']:.0%}", 17)
    label(draw, (x, 329), "ACTUAL MODEL IMAGE", 15, MUTED, True)
    with Image.open(root / evidence["input"]) as img:
        canvas.paste(img.convert("RGB").resize((292, 183), Image.Resampling.LANCZOS), (x, 357))
    label(draw, (x, 559), "AFTER THIS COMMAND", 14, MUTED, True)
    label(draw, (x, 588), f"Contacts   {outcome['contacts']}     People hit   {outcome['peopleHit']}", 17)
    if outcome["reason"]:
        label(draw, (x, 625), "Ended: " + outcome["reason"].replace("_", " "), 20, PAINT, True)
    label(draw, (24, 677), "Controller intervention   " + (row["intervention"] or "none").replace("_", " "), 16, MUTED)
    return canvas


def render(traces, output):
    if output.exists() or output.suffix.lower() != ".mp4":
        raise ValueError("Choose a new .mp4 path")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staged = Path(scratch) / "scenes.mp4"
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1600x732", "-r", "5", "-i", "-", "-an", "-c:v", "libx264", "-threads", "2",
               "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staged)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for path in traces:
                with path.open() as f:
                    rows = map(json.loads, f)
                    previous = next(rows)
                    for current in rows:
                        if current["frame"] != previous["frame"] + 12 or "cameraEvidence" not in previous:
                            raise ValueError(f"Missing decision evidence at {path.name} frame {previous['frame']}")
                        encoder.stdin.write(frame(path.parent, previous, current["evaluation"]).tobytes())
                        previous = current
                    if "decision" in previous or not previous["evaluation"]["reason"]:
                        raise ValueError("Expected a terminal observation after the last decision")
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Scene video encoding failed")
        os.link(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    render(args.traces, args.output)
