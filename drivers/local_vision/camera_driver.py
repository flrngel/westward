# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mlx-vlm==0.8.1", "pillow>=11", "opencv-python-headless==4.14.0.94"]
# [tool.uv]
# exclude-dependencies = ["opencv-python"]
# ///
"""Drive an experiment using four camera images. Emit each accepted gear and decision."""
from collections import deque
from statistics import median
import argparse
import io
import json
import math
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from mlx_vlm import load
from PIL import Image, ImageDraw

if __package__:
    from .road_perception import RoadPerception, FOCAL, HORIZON, CAMERA_HEIGHT, FORWARD_RANGE_M, CAMERA_TO_BUMPER_M
    from .cruise import DEFAULT_MAX_MPH, MPS_PER_MPH, VisualLead, following_target, mph_setting, stopping_speed
    from .drive import MODEL, REVISION
    from .recovery import ReverseRecovery
else:
    from road_perception import RoadPerception, FOCAL, HORIZON, CAMERA_HEIGHT, FORWARD_RANGE_M, CAMERA_TO_BUMPER_M
    from cruise import DEFAULT_MAX_MPH, MPS_PER_MPH, VisualLead, following_target, mph_setting, stopping_speed
    from drive import MODEL, REVISION
    from recovery import ReverseRecovery

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
from westward import Experiment, load_workers

CAMERAS = ("front-main", "left-pillar", "rear", "right-pillar")
QUESTIONS = {
    "pace": {"type": "choice", "instructions": "Judge only the motor lane the car occupies. Give people, cyclists, red lights, stopped vehicles and crossings priority. Traffic moving in other lanes does not establish clearance.", "criteria": {
        "proceed": "Clear motor lane straight ahead, with enough space to continue.",
        "follow": "There is moving traffic ahead, a nearby cyclist or a partially obscured crossing. Approach slowly with room to stop.",
        "stop": "Brake for a person or bicycle in or entering our path, a stopped lead vehicle, a red light or an obstructed route."}},
    "steering": {"type": "choice", "instructions": "Use the stripes and road edges in the forward camera to keep the car in its current lane. Choose a small steering correction only if needed.", "criteria": {
        "straight": "The lane ahead continues straight and is centered in the forward view.",
        "left": "The travel lane in the forward view bends or lies to our left. Steer slightly left.",
        "right": "The travel lane in the forward view bends or lies to our right. Steer slightly right."}},
}
PROMPT = ("You are controlling a simulated car. The large top image is the forward windshield view; "
          "the three small images along the bottom are left, rear, and right cameras. Use only these camera pixels.")

# The marks are projected from camera calibration alone. Give the model a
# full-size view for this question so a person is not lost among tiny tiles.
PEOPLE = {"path": {"type": "choice",
    "instructions": "Inspect the visible people and bicycles relative to the two cyan edge guides. Where are they relative to the path swept by the car?",
    "criteria": {"occupied": "A person or bicycle is between the guides or crossing into that corridor.",
                 "nearby": "A person or bicycle is near the corridor but still outside, parallel to it or waiting at its edge.",
                 "clear": "The motor vehicle path is clear of pedestrians and cyclists."}}}


def people_view(front):
    view = front.resize((480, 270), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(view)
    for sign in (-1, 1):
        for depth in (5, 7, 10, 14, 20, 27):
            points = [(1.5*(160 + sign*1.22*FOCAL/z), 1.5*(HORIZON + CAMERA_HEIGHT*FOCAL/z))
                      for z in (depth, depth*1.035)]
            draw.line(points, fill=(70, 220, 216), width=1)
    return view


# A separate centre crop lets D1 distinguish open pavement from a nearby
# vehicle without the opposite lanes and the three smaller images dominating.
LANE_SCENE = {"pace": {"type": "choice", "instructions": "What is in the middle of this photograph?",
    "criteria": {"proceed": "Empty road surface with lane markings.",
                 "follow": "The rear window, tires and bumper of a car.",
                 "stop": "A person walking or riding a bicycle."}}}


class CameraDriver:
    def __init__(self, model, max_mph=DEFAULT_MAX_MPH):
        self.model = model
        self.cruise = min(mph_setting(max_mph) * MPS_PER_MPH, stopping_speed(FORWARD_RANGE_M - CAMERA_TO_BUMPER_M))
        self.lead = VisualLead()
        self.recovery = ReverseRecovery()
        self.road = RoadPerception()
        self.speed = 0.
        self.motion_samples = deque(maxlen=3)
        self.last_time = None
        self.last_action = {"throttle": 0, "brake": 0, "gear": "D"}
        self.hold_until = 0.

    def decide(self, cameras, time):
        sheet = Image.new("RGB", (480, 360))
        for index, name in enumerate(CAMERAS):
            with Image.open(io.BytesIO(cameras[name])) as image:
                if index == 0:
                    forward_view = people_view(image)
                    w, h = image.size
                    lane_view = image.crop((w*.297, h*.431, w*.703, h*.819)).resize((448, 236), Image.Resampling.BILINEAR)
                size = (480, 270) if index == 0 else (160, 90)
                xy = (0, 0) if index == 0 else ((index - 1) * 160, 270)
                sheet.paste(image.resize(size, Image.Resampling.BILINEAR), xy)
        answers = self.model.system_one(PROMPT, QUESTIONS, media=[sheet])["answers"]
        wide_pace = answers["pace"]
        answers["pace"] = self.model.system_one("Identify the contents of this cropped forward road image.",
                                                 LANE_SCENE, media=[lane_view])["answers"]["pace"]
        pace, steer = answers["pace"]["choice"], answers["steering"]["choice"]
        person = self.model.system_one("Forward vehicle camera. Cyan marks show the two edges of the car's straight-ahead path.",
                                       PEOPLE, media=[forward_view])["answers"]["path"]
        cues = self.road.update(cameras, time)
        dt = 0 if self.last_time is None else min(1., max(0., time-self.last_time))
        self.last_time = time
        # Predict between reliable visual motion estimates using only commands
        # previously sent by this policy. Never read simulator speed or contacts.
        gas, brake = self.last_action["throttle"], self.last_action["brake"]
        accel = 4.8*gas*(self.last_action["gear"] == "D") - .8*(1-gas) - 7.*brake
        self.speed = max(0., self.speed + dt*accel)
        measured = cues["speedMps"]
        self.motion_samples.append(measured)
        valid = [v for v in self.motion_samples if v is not None]
        if valid:
            estimate = max(0., median(valid))
            self.speed += max(-.7, min(1.5, .65 * (estimate - self.speed)))
        # Camera depth is measured from the windshield; the bumper is 1.67 m ahead.
        distance = cues["obstacleM"]
        gap, lead_speed = self.lead.update(time, max(0., distance-CAMERA_TO_BUMPER_M) if distance is not None else None, self.speed)
        visual_steer = cues["steer"]
        target, reason = self.cruise, "open lane"
        if visual_steer is None:
            visual_steer = {"straight": 0., "left": -.085, "right": .085}[steer]
            target, reason = min(target, 12*MPS_PER_MPH), "lane markings uncertain"
        else:
            curvature = abs(math.tan(math.radians(visual_steer*450/14.5))/2.8)
            target = min(target, math.sqrt(2.2/max(.001,curvature)))
        if gap is not None:
            following = following_target(target, self.speed, lead_speed, gap)
            if following < target:
                target, reason = following, "follow visual gap"
        elif pace == "follow" or wide_pace["choice"] == "follow":
            target, reason = min(target, self.cruise*.70), "lead visible; range uncertain"
        if person["choice"] == "nearby":
            target = min(target, 12*MPS_PER_MPH)
        occupied = person["choice"] == "occupied" and (person["confidence"] >= .55 or (gap is not None and gap < 18))
        if occupied or (pace == "stop" and answers["pace"]["confidence"] >= .65) or wide_pace["choice"] == "stop":
            target, reason = 0., "person in path" if occupied else "model stop"
        elif gap is not None and (gap < 2.7 + .45*self.speed + max(0., self.speed**2-lead_speed**2)/10.
                                  or (lead_speed < .75 and gap < 3.8)):
            target, reason = 0., "braking clearance"
        if target <= .05:
            target = 0.
            self.hold_until = time + .65
        elif time < self.hold_until:
            target, reason = 0., "confirm clearance"
        demand = 1.15*(target-self.speed) + .72 + .0024*self.speed**2
        forward = dict(gear="D", steer=round(visual_steer, 4),
                       throttle=round(min(.74, max(0., demand/5.6)), 4) if target else 0.,
                       brake=round(min(.95, max(0., -demand/7.)), 4) if target else .85)
        action, recovery = self.recovery.command(time, cameras, forward, self.model)
        self.last_action = action
        return action, {"answers": answers, "person": person, "camera": cues, "estimatedSpeedMps": self.speed, "targetMps": target,
                        "widePace": wide_pace, "leadGapM": gap, "leadSpeedMps": lead_speed,
                        "targetMph": target/MPS_PER_MPH, "estimatedSpeedMph": self.speed/MPS_PER_MPH,
                        "reason": reason, "recovery": recovery}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--seed", type=int, default=8421)
    parser.add_argument("--ticks", type=int, default=2400)
    parser.add_argument("--max-mph", type=mph_setting, default=DEFAULT_MAX_MPH, help="Scenario cruise ceiling in mph (default 30)")
    args = parser.parse_args()
    path = snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.safetensors", "*.json", "*.jinja"])
    policy = CameraDriver(load(path)[0], args.max_mph)
    env = Experiment(load_workers(args.manifest)[0])
    row = env.reset(seed=args.seed, origin="burnside", destination="nike",
                    cameras=CAMERAS, quality="studio", width=640, maxTicks=args.ticks)
    while not (row.terminated or row.truncated):
        frame = row.frame
        action, decision = policy.decide(row.observation, row.time)
        row = env.step(action, ticks=12)
        print(json.dumps(dict(episodeId=row.episode_id, frame=frame, acceptedThrough=row.frame,
                              command=action, **decision)), flush=True)


if __name__ == "__main__":
    main()
