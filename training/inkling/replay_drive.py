# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow>=11"]
# ///
"""Render a local driving trace, verifying the simulated result of every recorded command."""

import argparse
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.cruise import MPS_PER_MPH
from drivers.local_vision.render_demo import OTHER_VIEWS, font
from training.westward import Experiment, load_workers


MANEUVERS = ("Hold", "Approach stop", "Creep", "Follow", "Proceed", "Ease left", "Ease right", "Reverse")


def frame_image(row, record, name):
    image = Image.new("RGB", (1280, 720), "#121c20")
    draw = ImageDraw.Draw(image)

    def text(x, y, message, size, color="#f5f5f0", bold=False):
        draw.text((x, y), message, font=font(size, bold), fill=color, anchor="lt")

    def camera(key, x, y, w, h, title_size):
        with Image.open(io.BytesIO(row.observation[key])) as view:
            image.paste(view.resize((w, h), Image.Resampling.BILINEAR), (x, y))
        title = key.replace("-", " ").upper()
        width = draw.textlength(title, font=font(title_size, True))
        draw.rectangle((x, y, x + width + 14, y + title_size + 10), fill="#121c20")
        text(x + 6, y + 4, title, title_size, bold=True)

    text(20, 15, "Burnside Bridge to Nike", 26, bold=True)
    text(820, 19, name, 20, "#99e1c1", True)
    camera("front-main", 20, 59, 848, 477, 16)
    for i, key in enumerate(OTHER_VIEWS):
        camera(key, 20 + i * 178, 560, 174, 98, 11)
    cmd, ev = record["command"], record["evaluator"]
    choice = record["decision"]
    text(900, 84, "MODEL DECISION", 16, "#acc0c4", True)
    text(900, 123, MANEUVERS[ord(choice[0]) - ord("A")], 35, bold=True)
    text(900, 176, f"{choice}     Rack command   {cmd['steer']:+.2f}", 21)
    text(900, 235, f"{abs(row.info['speedMps']) / MPS_PER_MPH:.1f} mph", 47, bold=True)
    text(900, 312, f"Throttle   {cmd['throttle']:.0%}", 22)
    text(900, 353, f"Brake       {cmd['brake']:.0%}", 22)
    text(900, 412, f"Route progress   {ev['routeProgressM'] - ev['progressM']:.0f} m", 19)
    text(900, 448, "AFTER THIS COMMAND", 13, "#acc0c4", True)
    text(900, 470, f"Contacts   {ev['collisions']}     People hit   {ev['peopleHit']}", 18)
    if ev["reason"]:
        text(900, 498, "Ends: " + ev["reason"].replace("_", " "), 20, "#ffc488", True)
    text(20, 682, f"Simulation  {row.time:.1f} s     |     Decision frame  {record['frame']:,}", 17)
    text(777, 682, f"Controller intervention   {(record['intervention'] or 'none').replace('_', ' ')}", 17)
    return image


def render(args):
    playback_rate = getattr(args, "playback_rate", 1.0)
    if not math.isfinite(playback_rate) or playback_rate <= 0:
        raise ValueError("Playback rate must be positive and finite")
    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        raise ValueError("Choose a new .mp4 path")
    worker = Experiment(load_workers(args.manifest)[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary, args.trace.open() as trace:
        staged = Path(temporary) / "drive.mp4"
        row = worker.reset(onboard="navigation", seed=args.seed, origin="burnside", destination="nike",
                           routeIndex=2, density="moderate", quality="studio", width=640,
                           cameras=["front-main", *OTHER_VIEWS], maxTicks=args.ticks)
        command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", "1280x720", "-r", f"{5 * playback_rate:.8g}", "-i", "-", "-an", "-c:v",
                   "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "19",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staged)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            count = 0
            for line in trace:
                record = json.loads(line)
                ev = record["evaluator"]
                if row.frame != record["frame"]:
                    raise ValueError(f"Frame mismatch at {row.frame}")
                decision_view = row
                row = worker.step(record["command"], ticks=ev["endFrame"] - row.frame)
                for key in ("progressM", "remainingM", "speedMps", "collisions", "peopleHit", "cyclistsHit"):
                    if not math.isclose(row.info[key], ev[key], rel_tol=0, abs_tol=0.002):
                        raise ValueError(f"Replay diverged at frame {row.frame} for {key}")
                if row.frame != ev["endFrame"] or abs(row.time - ev["timeS"]) > 0.0001:
                    raise ValueError("The replay clock diverged")
                encoder.stdin.write(frame_image(decision_view, record, args.label).tobytes())
                count += 1
            encoder.stdin.close()
            if not count or encoder.wait():
                raise RuntimeError("Empty trace or video encoding failure")
        os.link(staged, args.output)
    print(f"Rendered {count} verified decisions to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--label", required=True, help="Model label for this recorded trace")
    parser.add_argument("--ticks", type=int, default=216000)
    parser.add_argument("--playback-rate", type=float, default=1, help="Simulated seconds per video second")
    render(parser.parse_args())
