# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow>=11"]
# ///
"""Render the bridge benchmark with model decisions and operator measurements."""
import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from cruise import MPS_PER_MPH
from render_demo import font

BG, PANEL, LINE = "#101c21", "#18282e", "#34464c"
WHITE, MUTED, GREEN, GOLD, RED = "#f1f4ed", "#b2c4c5", "#7de5bc", "#ffce77", "#ff998d"
VIEWS = ("left-pillar", "rear", "right-pillar")


def rows(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def photo(path, width, height):
    with Image.open(path) as image:
        return image.resize((width, height), Image.Resampling.BILINEAR)


def panel(front, sides, row, state, version, map_image=None):
    image = Image.new("RGB", (1440, 864), BG)
    draw = ImageDraw.Draw(image)

    def label(x, y, value, size=20, color=WHITE, bold=False):
        draw.text((x, y), str(value), font=font(size, bold), fill=color, anchor="lt")

    def rule(y):
        draw.line((1032, y, 1386, y), fill=LINE)

    def badge(x, y, value):
        w = draw.textlength(value, font=font(16, True))
        draw.rectangle((x, y, x + w + 18, y + 29), fill=BG)
        label(x + 9, y + 7, value, 16, bold=True)

    label(28, 22, "Westward", 35, bold=True)
    label(213, 31, "Burnside Bridge  /  Westbound", 23)
    label(1010, 34, f"CAMERA-ONLY    /    D1-2B    /    V{version}", 17, GREEN, True)
    image.paste(front, (28, 78))
    badge(42, 92, "FRONT MAIN")
    for i, (name, side) in enumerate(zip(VIEWS, sides)):
        x = 28 + 322*i
        if i == 1 and map_image is not None:
            continue
        image.paste(side, (x, 632))
        badge(x + 8, 640, name.replace("-", " ").upper())

    draw.rectangle((1006, 78, 1412, 810), fill=PANEL)
    decision, action = row["decision"], row["command"]
    pace = decision["answers"]["pace"]
    accent = {"proceed": GREEN, "follow": GOLD, "stop": RED}[pace["choice"]]
    label(1032, 105, "VEHICLE SPEED", 17, MUTED, True)
    mph = abs(state["speed"]) / MPS_PER_MPH
    speed_text = f"{mph:.1f}"
    label(1028, 145, speed_text, 78, bold=True)
    label(1043 + draw.textlength(speed_text, font=font(78, True)), 181, "mph", 27, MUTED)
    label(1032, 241, "Cruise ceiling   30 mph", 22)
    rule(294)
    label(1032, 320, "MODEL DECISION", 17, MUTED, True)
    label(1029, 356, pace["choice"].capitalize(), 50, accent, True)
    label(1032, 425, f"Steering    {decision['answers']['steering']['choice'].capitalize()}", 21)
    label(1032, 466, f"Pedestrian path    {decision['person']['choice'].capitalize()}", 21)
    rule(516)
    if map_image is not None:
        label(1022, 539, f"OPERATOR MAP    /    {state['vehicles']} VEHICLES", 16, MUTED, True)
        image.paste(map_image, (1022, 574))
        draw.rectangle((350, 632, 666, 810), fill=PANEL)
        label(365, 648, decision["reason"].replace(";", ",").capitalize(), 19, bold=True)
        label(365, 680, f"Target   {decision['targetMph']:.1f} mph", 18)
    else:
        label(1032, 541, "APPLIED CONTROL", 17, MUTED, True)
        label(1032, 578, decision["reason"].replace(";", ",").capitalize(), 22, bold=True)
        label(1032, 618, f"Target   {decision['targetMph']:.1f} mph", 20)
    for i, (key, color) in enumerate((("throttle", GREEN), ("brake", RED))):
        x,y,span=(365,721+40*i,140) if map_image is not None else (1032,678+46*i,182)
        value = action[key]
        label(x, y, key.capitalize(), 20)
        draw.rectangle((x+88, y+7, x+88+span, y+16), fill=LINE)
        if value:
            draw.rectangle((x+88, y+7, x+88+span*value, y+16), fill=color)
        label(x+99+span, y, f"{value:.0%}", 20)
    label(28, 831, f"SIM  {state['time']:05.2f} s", 18, bold=True)
    label(230, 831, f"Distance  {state['odo']/0.3048:.0f} ft", 18, MUTED)
    label(480, 831, f"Collisions  {state['collisions']}     Pedestrians hit  {state['peopleHit']}", 18, MUTED)
    label(1010, 831, f"Decision frame  {row['frame']:,}", 18, MUTED)
    return image


def render(root, output):
    if output.exists():
        raise SystemExit(f"Output already exists: {output}")
    version = json.loads((root / "start.json").read_text())["version"]
    decisions = {r["frame"]: r for r in rows(root / "decisions.jsonl")}
    previous = None
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1440x864", "-r", "20", "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        try:
            for state in rows(root / "frames.jsonl"):
                key = state["decisionFrame"]
                if previous != key:
                    sides = [photo(root / f"{key:05d}-{name}.jpg", 316, 178) for name in VIEWS]
                    path = root / f"{key:05d}-map.png"
                    map_image = photo(path, 374, 222) if path.exists() else None
                    previous = key
                front = photo(root / f"{state['frame']:05d}.jpg", 960, 540)
                encoder.stdin.write(panel(front, sides, decisions[key], state, version, map_image).tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Video encoding failed")
        except BaseException:
            encoder.terminate()
            encoder.wait()
            output.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.recording, args.output)
