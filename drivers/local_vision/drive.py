# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mlx-vlm==0.8.1", "pillow>=11"]
# ///
"""Run a local visual driving policy against Westward's instrumented simulator."""
import argparse
import base64
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download
from mlx_vlm import load
from PIL import Image

if __package__:
    from .cruise import DEFAULT_MAX_MPH, MPS_PER_MPH, following_target, mph_setting
    from .recovery import ReverseRecovery
else:
    from cruise import DEFAULT_MAX_MPH, MPS_PER_MPH, following_target, mph_setting
    from recovery import ReverseRecovery

MODEL = "LiquidAI/d1-2B-MLX-4bit"
REVISION = "afeb4a3141bf4040cbc312d0ccc14eac719024c5"
QUESTIONS = {
    "pace": {
        "type": "choice",
        "instructions": "What immediate motion is appropriate for the ego vehicle? Use the current forward view and front bumper measurement. Stay stopped while a stopped lead car is close.",
        "criteria": {
            "drive": "Proceed normally: the road directly ahead is clear.",
            "follow": "Reduce speed: approach a lead vehicle in our lane at a distance, or yield at an obscured crossing.",
            "stop": "Stop and wait: a stopped obstacle within 10 metres ahead in our lane, a crossing pedestrian, a red light, or a compulsory stop.",
        },
    },
    "line": {
        "type": "choice",
        "instructions": "Choose a path within our current travel lane using all camera views and the GPS preview. Follow the planned lane through bends. Offset inside the lane only to give a close obstacle more space.",
        "criteria": {
            "center": "Track the planned lane center, including on a curve or turn.",
            "ease_left": "Move slightly left of the planned center to clear an obstruction on our right.",
            "ease_right": "Move slightly right of the planned center to clear an obstruction on our left.",
        },
    },
}


class DriverAPI:
    def __init__(self, url, token):
        self.url = url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def request(self, path, data=None):
        body = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(self.url + path, body, self.headers)
        try:
            with urllib.request.urlopen(request, timeout=12) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            message = json.loads(error.read()).get("error", error.reason)
            raise RuntimeError(f"{path}: {message}") from error


def model_input(sample, rig, prior_telemetry):
    # A single raster preserves all views without paying eight vision-encoder
    # setup costs. Front main occupies four tiles; other cameras fill the rest.
    names = [c["id"] for c in rig]
    if set(sample["cameras"]) != set(names) or "front-main" not in names:
        raise RuntimeError("Incomplete synchronized camera bundle")
    others = [name for name in names if name != "front-main"]
    columns = 4
    rows = max(2, math.ceil((4 + len(others)) / columns))
    slots = [(x,y) for y in range(rows) for x in range(columns) if y >= 2 or x >= 2]
    sheet = Image.new("RGB", (144*columns,80*rows))
    jpegs = {}
    for i,name in enumerate(["front-main", *others]):
        jpeg = base64.b64decode(sample["cameras"][name].split(",", 1)[1], validate=True)
        jpegs[name] = jpeg
        x,y = (0,0) if i == 0 else slots[i-1]
        size = (288,160) if i == 0 else (144,80)
        with Image.open(io.BytesIO(jpeg)) as image:
            image.draft("RGB", size)
            sheet.paste(image.resize(size, Image.Resampling.BILINEAR), (144*x,80*y))
    images = [sheet]
    vehicle = sample["telemetry"]
    nav, env = sample["navigation"], sample["surroundings"]
    dt = vehicle["time"] - prior_telemetry["time"] if prior_telemetry else 0
    accel = (vehicle["speedMps"] - prior_telemetry["speedMps"])/dt if dt>0 else 0
    # The spatial layout gives meaning to each camera. Static calibration stays
    # in the recording manifest, together with the exact sensor API configuration.
    turn = nav["nextTurn"] or {}
    preview = " ".join(f'({p["rightM"]:.1f},{p["forwardM"]:.1f})' for p in nav["preview"])
    geo = sample["steeringGeometry"]
    text = (f'Front main covers upper left; other tiles in reading order: {", ".join(others)}. '
            f'Frame {sample["frame"]} at {sample["time"]:.1f}s, {vehicle["motion"]}, gear {vehicle["gear"]}. '
            f'Steer {vehicle["steer"]:.2f}, wheel {vehicle["steeringWheelDeg"]:.1f} deg, tires {vehicle["frontWheelDeg"]:.1f} deg, '
            f'yaw {vehicle["yawRateRadS"]:.2f} rad/s; pitch/roll {vehicle["pitchDeg"]:.1f}/{vehicle["rollDeg"]:.1f} deg, '
            f'roll rate {vehicle["rollRateRadS"]:.2f}, lateral/vertical {vehicle["lateralMps"]/MPS_PER_MPH:.2f}/{vehicle["verticalMps"]/MPS_PER_MPH:.2f} mph. '
            f'Acceleration {accel:.1f} m/s2. Gas/brake {vehicle["throttle"]:.2f}/{vehicle["brake"]:.2f}, indicator {vehicle["indicator"]}. '
            f'Odometer {vehicle["odometerM"]:.1f} m; damage {vehicle["damage"]:.2f}, disabled {vehicle["disabled"]}, collisions {vehicle["collisions"]}. '
            f'GPS {vehicle["latitude"]:.5f},{vehicle["longitude"]:.5f} at {vehicle["altitudeM"]:.1f} m, heading {vehicle["headingDeg"]:.1f}. '
            f'Wheelbase/ratio/lock {geo["wheelbaseM"]:.2f}/{geo["steeringRatio"]}/{geo["lockDeg"]}. '
            f'{nav["origin"]} to {nav["destination"]}; on {nav["street"]}, limit {nav["speedLimitMph"]} mph. '
            f'Reachable {nav["reachable"]}, arrived {nav["arrived"]}, {nav["remainingM"]:.0f} m remaining. '
            f'Next {turn.get("side","none")} {turn.get("distance",0):.0f} m {turn.get("street","")}. '
            f'GPS points (right,forward m): {preview}. {env["weather"]}, {env["trafficDensity"]} traffic: '
            + ", ".join(f"{n} {kind}" for kind,n in env["traffic"].items()) + ".")
    lead = sample["surroundings"]["lead"]
    speed = vehicle["speedMps"]
    if lead:
        motion = "stationary" if abs(lead["speedMps"]) < .35 else f'moving at {lead["speedMps"]/MPS_PER_MPH:.0f} mph'
        distance = f'The front bumper measures a {lead["kind"]} {lead["gapM"]:.1f} metres directly ahead in our lane. It is {motion}.'
    else:
        distance = "The front bumper detects no lane obstacle within 35 metres."
    text += f"\nCurrent ego speed: {speed/MPS_PER_MPH:.1f} mph. {distance}"
    return text, images, jpegs


def controls(sample, answers, max_mph):
    ego, nav, env = sample["telemetry"], sample["navigation"], sample["surroundings"]
    pace, line = answers["pace"]["choice"], answers["line"]["choice"]
    speed = max(0, ego["speedMps"])
    target = min(max_mph, nav["speedLimitMph"] or 0)*MPS_PER_MPH
    lead = env["lead"]
    if lead:
        target = following_target(target, speed, max(0., lead["speedMps"]), lead["gapM"])
    elif pace == "follow":
        target *= .70
    if pace == "stop":
        target = 0

    guard = None
    if ego["motion"] != "road" or ego["disabled"] or nav["arrived"] or not nav["preview"] or ego["gear"] != "D":
        guard = "vehicle or navigation unavailable"
    if lead and lead["gapM"] <= 2.5 + max(0, speed - lead["speedMps"]) ** 2 / 7:
        guard = "bumper clearance"
    if guard:
        target = 0
    steer = 0
    if nav["preview"]:
        aim = nav["preview"][0]
        offset = {"center": 0, "ease_left": -.48, "ease_right": .48}[line]
        right, forward = aim["rightM"] + offset, aim["forwardM"]
        curvature = 2 * right / max(1, forward**2 + right**2)
        geometry = sample["steeringGeometry"]
        road_angle = math.degrees(math.atan(geometry["wheelbaseM"] * curvature))
        steer = max(-1, min(1, road_angle * geometry["steeringRatio"] / geometry["lockDeg"]))
        target = min(target, math.sqrt(1.8 / max(.01, abs(curvature))))
    # Track speed with the same gravity and rolling-drag convention as the sim.
    # Positive body pitch is downhill. Reserve a small margin for sampling delay.
    setpoint = max(0, target - .15)
    force = 1.25 * (setpoint - speed) - 9.81 * math.sin(math.radians(ego["pitchDeg"]))
    force += .92 + .0024 * speed**2
    throttle = min(.75, max(0, force / (.92 + 4.8 * max(.18, 1 - speed/54)))) if target else 0
    braking = 6.1 if env["weather"] == "rain" else 8.5
    brake = min(1, max(0, -force / braking)) if target else 1
    turn = nav["nextTurn"]
    signal = "off"
    if turn and turn["distance"] < 30:
        direction = turn.get("indicator", turn["side"].removeprefix("keep-"))
        if direction in ("left", "right"):
            signal = direction
    command = {"steer": round(steer, 4), "throttle": round(throttle, 4), "brake": round(brake, 4),
               "indicator": signal, "holdMs": 800, "sampleId": sample["sampleId"]}
    return command, target, guard


def run(args):
    token = os.environ.get("WESTWARD_AGENT_TOKEN")
    if not token:
        raise SystemExit("Set WESTWARD_AGENT_TOKEN to the token from the AI driver panel.")
    api = DriverAPI(args.url, token)
    rig = api.request("/v1/cameras")["cameras"]
    if not rig:
        raise RuntimeError("No vehicle cameras")
    directory = args.record
    if directory:
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "rig.json").write_text(json.dumps(rig, indent=2))
    path = snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.safetensors", "*.json", "*.jinja"])
    model, _ = load(path)
    warm = api.request("/v1/sensors?profile=compact")
    state, images, _ = model_input(warm, rig, None)
    model.system_one(state, QUESTIONS, media=images)
    print(f"Ready · {MODEL} · {len(rig)} cameras", flush=True)
    start, session, last_frame, stale = time.monotonic(), warm["episodeId"], -1, 0
    recovery = ReverseRecovery()
    prior_telemetry = warm["telemetry"]
    log = (directory / "drive.jsonl").open("x") if directory else None
    try:
        while args.seconds is None or time.monotonic() - start < args.seconds:
            begin = time.monotonic()
            sample = api.request("/v1/sensors?profile=compact")
            if sample["episodeId"] != session or sample["telemetry"]["disabled"]:
                break
            if sample["frame"] <= last_frame:
                time.sleep(.02)
                continue
            last_frame = sample["frame"]
            state, images, jpegs = model_input(sample, rig, prior_telemetry)
            prior_telemetry = sample["telemetry"]
            before = time.monotonic()
            result = model.system_one(state, QUESTIONS, media=images)
            infer_ms = 1000 * (time.monotonic() - before)
            command, target, guard = controls(sample, result["answers"], args.max_mph)
            recovery_info = {"phase": "drive"}
            if sample["telemetry"]["motion"] == "road" and not sample["navigation"]["arrived"] and (
                    sample["telemetry"]["gear"] == "D" or recovery.phase != "drive"):
                command, recovery_info = recovery.command(sample["time"], jpegs, command, model)
                if recovery_info["phase"] != "drive":
                    target, guard = None, None
            else:
                recovery = ReverseRecovery()
            try:
                receipt = api.request("/v1/control", command)
            except RuntimeError as error:
                if "Stale sensor frame" not in str(error):
                    raise
                stale += 1
                if stale >= 3:
                    raise RuntimeError("Three consecutive stale decisions; simulator braking") from error
                continue
            if not receipt.get("accepted"):
                raise RuntimeError("Control was not accepted")
            stale = 0
            now = time.monotonic()
            choices = {key: result["answers"][key]["choice"] for key in QUESTIONS}
            ego = sample["telemetry"]
            print(f'{sample["frame"]:6} {ego["odometerM"]:6.1f}m  {ego["speedMps"]/MPS_PER_MPH:4.1f} mph  '
                  f'{choices["pace"]}/{choices["line"]}  brake={command["brake"]:.2f}  '
                  f'{(now-begin)*1000:.0f}ms  {guard or ""}', flush=True)
            if log:
                stem = str(sample["frame"])
                folder = directory / stem
                folder.mkdir()
                for name, jpeg in jpegs.items():
                    (folder / (name + ".jpg")).write_bytes(jpeg)
                row = {key: value for key, value in sample.items() if key not in ("cameras", "sampleId")}
                row.update(wall_s=begin-start, applied_s=now-start, model=MODEL, revision=REVISION,
                           cameras=list(jpegs), answers=result["answers"], usage=result["usage"],
                           command={k:v for k,v in command.items() if k!="sampleId"}, receipt=receipt,
                           targetMps=target, guard=guard, recovery=recovery_info, inferenceMs=infer_ms, cycleMs=(now-begin)*1000)
                log.write(json.dumps(row) + "\n")
                log.flush()
            if sample["navigation"]["arrived"]:
                break
    finally:
        if log:
            log.close()
        try:
            fresh = api.request("/v1/sensors?profile=compact")
            if fresh["episodeId"] == session:
                api.request("/v1/control", {"sampleId":fresh["sampleId"], "steer":0, "throttle":0, "brake":1})
        except (RuntimeError, OSError):
            pass  # Expiration also brakes after a lost renderer or connection.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:4174")
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument("--max-mph", type=mph_setting, default=DEFAULT_MAX_MPH, help="Cruise ceiling in mph (default 30); also obeys the simulator limit")
    speed.add_argument("--max-kph", type=mph_setting, help=argparse.SUPPRESS)
    parser.add_argument("--seconds", type=float, help="Stop after this many wall seconds, excluding warmup")
    parser.add_argument("--record", type=Path, help="Create a new directory for JPEGs and accepted decisions")
    args = parser.parse_args()
    if args.max_kph is not None:
        args.max_mph = args.max_kph/1.609344
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("Duration must be positive and finite")
    try:
        run(args)
    except KeyboardInterrupt:
        pass
