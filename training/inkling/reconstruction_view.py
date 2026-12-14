"""Draw the vehicle-relative estimates in a driving prompt, before the corresponding action."""

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from drivers.local_vision.camera_context import HORIZON_PX
from drivers.local_vision.render_demo import font
from drivers.local_vision.road_perception import CAMERA_HEIGHT, DEPTH, FOCAL, HEIGHT, HORIZON, WIDTH

INK, MUTED, LINE = "#eff6f4", "#a7b9bb", "#35484c"
PAINT, VEHICLE, VULNERABLE, UPRIGHT = "#6ce0bd", "#78cafa", "#ffc47b", "#cf9cf6"
ASPECT = {"red": "#ff7573", "amber": "#ffc36a", "green": "#7ae4a1"}
RIG = json.loads((Path(__file__).resolve().parents[2] / "src/rig.json").read_text())
FRONT_Z = next(camera["position"][2] for camera in RIG if camera["id"] == "front-main")
BG, PANEL = "#10191c", "#19272a"


def label(draw, xy, value, size=17, color=INK, bold=False):
    draw.text(xy, str(value), font=font(size, bold), fill=color, anchor="lt")


def lane_segment(lane):
    # The paint estimator samples rows 105..174 in the calibrated 320 x 180 view.
    # Draw its straight fit only over that sampling range.
    slope = math.tan(math.radians(lane["headingDeg"]))
    return [(lane["offsetM"] + z * slope, z) for z in (float(DEPTH[174]), float(DEPTH[105]))]


def front_overlay(photo, state):
    w, h = photo.size
    draw = ImageDraw.Draw(photo)

    def ground_pixel(x, z):
        return (WIDTH / 2 + FOCAL * x / z) * w / WIDTH, (HORIZON + FOCAL * CAMERA_HEIGHT / z) * h / HEIGHT

    lane = state["laneFromPaint"]
    if lane:
        pixels = [ground_pixel(x, z) for x, z in lane_segment(lane)]
        draw.line(pixels, fill="#113f38", width=6)
        draw.line(pixels, fill=PAINT, width=3)

    # Project the estimated ground contacts, with no assumed object width or height.
    captions = []
    for obj in state["roadUsers"]:
        x, z = obj["xzM"]
        if z <= FRONT_Z + 0.1:
            continue
        u, v = ground_pixel(x, z - FRONT_Z)
        if not (5 < u < w-5 and 5 < v < h-5):
            continue
        color = VULNERABLE if obj["kind"] in ("pedestrian", "bicycle", "motorcycle") else VEHICLE
        draw.line((u-5, v-4, u, v, u+5, v-4), fill=color, width=3)
        caption = f"{obj['kind']} {z:.0f}m"
        tw = draw.textlength(caption, font=font(13, True)) + 8
        left = max(2, min(w-tw-2, u+6))
        top = max(2, min(h-21, v+3))
        if len(captions) < 3 and all(abs(left-a)>85 or abs(top-b)>21 for a,b in captions):
            draw.rectangle((left, top, left+tw, top+18), fill=BG)
            label(draw, (left+4, top+2), caption, 13, color, True)
            captions.append((left, top))

    match = state.get("forwardContext", {}).get("uprightAppearance")
    if match:
        # The V5 prompt carries a rounded bearing and the actual template height.
        height = match["windowHeightPx"]
        center = 216 + 463 * math.tan(math.radians(match["bearingDeg"]))
        top = round(HORIZON_PX - 0.25 * height)
        box = ((center-height/4)*w/432, top*h/243, (center+height/4)*w/432, (top+height)*h/243)
        draw.rectangle(box, outline=UPRIGHT, width=2)


def plot(state, size=(450, 466)):
    """Use the same forward and lateral scale; leave unobserved road geometry blank."""
    img = Image.new("RGB", size, PANEL)
    draw = ImageDraw.Draw(img)
    w, h = size
    scale = min((w - 55) / 48, (h - 36) / 56)
    cx, cz = w / 2, h - 8 * scale

    def xy(x, z):
        return cx + scale * x, cz - scale * z

    for x in range(-20, 21, 10):
        px, _ = xy(x, 0)
        draw.line((px, 0, px, h), fill=LINE)
    for z in range(0, 51, 10):
        _, py = xy(0, z)
        if py < 6:
            continue
        draw.line((0, py, w, py), fill=LINE)
        label(draw, (8, py + 4), f"{z} m", 12, MUTED)
    lane = state["laneFromPaint"]
    if lane:
        draw.line([xy(x, z) for x, z in lane_segment(lane)], fill=PAINT, width=4)

    for obj in state["roadUsers"]:
        x, y = xy(*obj["xzM"])
        vulnerable = obj["kind"] in ("pedestrian", "bicycle", "motorcycle")
        color = VULNERABLE if vulnerable else VEHICLE
        if vulnerable:
            draw.polygon([(x, y-5), (x+5, y), (x, y+5), (x-5, y)], fill=color)
        else:
            draw.rectangle((x-4, y-4, x+4, y+4), fill=color)
    for candidate in state.get("frontMotion", {}).get("uprights", []):
        x, y = xy(candidate["lateralM"], candidate["depthM"])
        draw.ellipse((x-6, y-6, x+6, y+6), outline=UPRIGHT, width=2)
    for head in state["signalHeads"]:
        x, y = xy(*head["xzM"])
        draw.ellipse((x-6, y-6, x+6, y+6), fill=ASPECT.get(head["aspect"], MUTED), outline=INK, width=2)
    draw.polygon([(cx, cz-9), (cx+6, cz+7), (cx, cz+4), (cx-6, cz+7)], fill=INK)
    label(draw, (cx+12, cz+7), "EGO", 12, INK, True)
    return img


def reconstruction_panel(canvas, state, origin):
    x, y = origin
    draw = ImageDraw.Draw(canvas)
    label(draw, (x, y), "Camera reconstruction", 27, bold=True)
    label(draw, (x, y+38), "Vehicle coordinates   /   forward up, right positive", 15, MUTED)
    canvas.paste(plot(state), (x, y+65))
    legend = ((VEHICLE, "Vehicle"), (VULNERABLE, "Rider / person"), (UPRIGHT, "Upright candidate"))
    for offset, (color, name) in zip((0, 109, 265), legend):
        draw.ellipse((x+offset, y+550, x+offset+8, y+558), fill=color)
        label(draw, (x+offset+15, y+548), name, 14, MUTED)
    label(draw, (x, y+579), "Mint line: lane center fitted from visible paint", 15, PAINT)


def readings(canvas, state, origin):
    draw = ImageDraw.Draw(canvas)
    x, y = origin
    lane = state["laneFromPaint"]
    label(draw, (x, y), "LANE PAINT", 14, MUTED, True)
    if lane:
        label(draw, (x, y+26), f"{lane['offsetM']:+.2f} m  /  {lane['headingDeg']:+.1f}°", 22, PAINT, True)
        label(draw, (x, y+57), f"{lane['inlierFraction']:.0%} of paint samples fit", 15, MUTED)
    else:
        label(draw, (x, y+26), "No fit", 22, MUTED, True)
    lights = state.get("forwardContext", {}).get("nearAxisLights")
    label(draw, (x+249, y), "FORWARD LIGHT CANDIDATES", 14, MUTED, True)
    if lights:
        for i, head in enumerate(lights):
            label(draw, (x+249, y+26+i*26),
                  f"{head['aspect'].title()}   {head['bearingDeg']:+.1f}°   /   {head['views']} views",
                  18, ASPECT.get(head["aspect"], INK), True)
    else:
        label(draw, (x+249, y+26), "None observed" if lights is not None else "Unavailable", 20, MUTED)
    sign = state["stopSign"]
    label(draw, (x+552, y), "STOP SIGN TRACK", 14, MUTED, True)
    label(draw, (x+552, y+26), sign["state"].replace("_", " ").capitalize(), 19, bold=True)
    if "signAheadM" in sign:
        label(draw, (x+552, y+55), f"{sign['signAheadM']:.1f} m ahead", 15, MUTED)
