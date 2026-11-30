# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow>=11"]
# ///
"""Render an accepted-decision recording at its original wall-clock pace."""
import argparse
import json
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

if __package__:
    from .cruise import MPS_PER_MPH
else:
    from cruise import MPS_PER_MPH

BG, PANEL, INK, MUTED, LINE = "#111820", "#1a252e", "#f3f5f2", "#adbac4", "#354551"
GREEN, AMBER, RED = "#65dbb0", "#f9c771", "#ff8a80"
OTHER_VIEWS = ["front-wide", "front-narrow", "left-pillar", "right-pillar", "left-repeater", "right-repeater", "rear"]


@lru_cache(maxsize=None)
def font(size, bold=False):
    paths = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
             "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def panel(root, row, overhead):
    image = Image.new("RGB", (1600, 900), BG)
    draw = ImageDraw.Draw(image)
    ego, nav, cmd = row["telemetry"], row["navigation"], row["command"]
    lead = row["surroundings"]["lead"]
    pace, line = (row["answers"][k]["choice"] for k in ("pace", "line"))
    accent = RED if pace == "stop" or row["guard"] else AMBER if pace == "follow" else GREEN
    folder = root / str(row["frame"])

    def label(x, y, value, size=20, color=INK, bold=False):
        draw.text((x, y), str(value), font=font(size, bold), fill=color, anchor="lt")

    def photo(name, x, y, w, h):
        with Image.open(folder / (name + ".jpg")) as photo_image:
            image.paste(ImageOps.fit(photo_image, (w,h), method=Image.Resampling.BILINEAR), (x,y))

    label(32, 23, "Westward", 37, bold=True)
    draw.line((224,22,224,57), fill=LINE, width=2)
    label(245, 31, nav["street"] or "Portland", 23)
    label(1172, 31, "LOCAL  /  D1-2B  ·  MLX 4-BIT", 20, GREEN, True)
    draw.line((32,76,1568,76), fill=LINE)
    photo("front-main", 32, 96, 981, 552)
    draw.rounded_rectangle((48,112,215,148),6,fill=BG)
    label(59,121,"FRONT MAIN",18,INK,True)

    draw.rectangle((1036,96,1567,647),fill=PANEL)
    label(1057,111,"OPERATOR OVERHEAD" if overhead else "GPS ROUTE PREVIEW",16,MUTED,True)
    if not overhead:
        # Same map waypoints that the driver received, in the car's body frame.
        origin = (1302, 321)
        points = [origin] + [(origin[0]+p["rightM"]*6, origin[1]-p["forwardM"]*4.8) for p in nav["preview"]]
        if len(points) > 1:
            draw.line(points,fill=GREEN,width=4)
            for x,y in points[1:]:
                draw.ellipse((x-4,y-4,x+4,y+4),fill=INK)
        draw.polygon([(1295,327),(1302,312),(1309,327)],fill=INK)

    label(1057,366,"MODEL DECISION",16,MUTED,True)
    phase = row.get("recovery", {}).get("phase", "drive")
    decision = {"reverse": "REVERSE", "brake": "BRAKE", "rejoin": "REJOIN", "wait": "WAIT"}.get(phase, pace.upper())
    label(1056,390,decision,43,AMBER if phase=="reverse" else accent,True)
    maneuver = {"reverse": "Back straight", "brake": "Shift to Drive", "wait": "Check clearance",
                "rejoin": "Turn " + cmd.get("indicator", "off")}.get(phase, {"center":"Track lane","ease_left":"Ease left","ease_right":"Ease right"}[line])
    label(1302,397,maneuver,23)
    label(1302,427,"Brake override" if row["guard"] else "Recovery" if phase!="drive" else "Within lane",15,RED if row["guard"] else MUTED)
    draw.line((1057,457,1546,457),fill=LINE)
    for x, name, value in [(1057,"SPEED",f'{ego["speedMps"]/MPS_PER_MPH:.1f} mph'),
                            (1230,"ODOMETER",f'{ego["odometerM"]:.1f} m'),
                            (1399,"LEAD GAP",f'{lead["gapM"]:.1f} m' if lead else ">35 m")]:
        label(x,477,name,15,MUTED,True)
        label(x,503,value,25,INK,True)
    labels = [("Throttle",cmd["throttle"],GREEN),("Brake",cmd["brake"],RED)]
    for i,(title,amount,color) in enumerate(labels):
        y=552+i*40
        label(1057,y,title,18)
        draw.rounded_rectangle((1156,y+4,1406,y+12),4,fill=LINE)
        if amount>0:
            draw.rounded_rectangle((1156,y+4,1156+250*amount,y+12),4,fill=color)
        label(1430,y,f'{amount:.0%}',18,INK,True)
    label(32,665,"SURROUND CAMERAS",16,MUTED,True)
    wheel = f'   Wheel {ego["steeringWheelDeg"]:+.1f}°' if "steeringWheelDeg" in ego else ""
    label(1057,665,f'Gear {ego.get("gear", "—")}  Steer {cmd["steer"]:+.3f}{wheel}   Loop {row["cycleMs"]:.0f} ms',17,MUTED)
    for i,name in enumerate(OTHER_VIEWS):
        x=32+i*221
        photo(name,x,694,210,118)
        label(x,821,name.replace("-"," ").upper(),15,MUTED,True)
    draw.line((32,852,1568,852),fill=LINE)
    label(32,868, f'FRAME {row["frame"]:,}   /   COMMAND ACCEPTED {row["receipt"]["frame"]:,}',16,MUTED)
    label(570,868, f'Simulation {row["time"]:.1f} s      Collisions {ego["collisions"]}      {ego["motion"].capitalize()}',16,MUTED)
    label(1260,868, f'RECORDING  +{row["applied_s"]:05.1f} s',16,INK,True)
    return image


def render(args):
    rows = [json.loads(line) for line in (args.recording / "drive.jsonl").read_text().splitlines() if line]
    if not rows:
        raise SystemExit("No accepted decisions in this recording")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    with tempfile.TemporaryDirectory(prefix="westward-film-") as tmp:
        tmp = Path(tmp)
        sequence = ["ffconcat version 1.0"]
        last_duration = .2
        for i,row in enumerate(rows):
            file = f"panel-{i:05d}.jpg"
            panel(args.recording, row, bool(args.overhead)).save(tmp/file, quality=91)
            if i+1<len(rows):
                last_duration = rows[i+1]["applied_s"]-row["applied_s"]
            sequence.extend([f"file '{file}'", f"duration {last_duration:.6f}"])
        sequence.append(f"file '{file}'")
        playlist = tmp/"sequence.ffconcat"
        playlist.write_text("\n".join(sequence)+"\n")
        command = ["ffmpeg","-hide_banner","-loglevel","error","-n","-f","concat","-safe","0","-i",str(playlist)]
        if args.overhead:
            offset = args.overhead_lead + rows[0]["applied_s"]
            command += ["-ss",str(offset),"-i",str(args.overhead),"-filter_complex",
                        "[0:v]fps=25[panels];[1:v]scale=490:206:force_original_aspect_ratio=increase,crop=490:206,setsar=1[road];[panels][road]overlay=1057:139"]
        else:
            command += ["-vf","fps=25"]
        command += ["-an","-c:v","libx264","-preset","fast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(args.output)]
        subprocess.run(command,check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--overhead",type=Path,help="Optional continuous operator camera footage")
    parser.add_argument("--overhead-lead",type=float,default=0,help="Seconds from footage start to driver readiness")
    render(parser.parse_args())
