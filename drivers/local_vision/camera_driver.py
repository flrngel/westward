# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mlx-vlm==0.8.1", "pillow>=11", "opencv-python-headless>=4.8,<5"]
# ///
"""Drive an experiment using four camera images. Emit each accepted gear and decision."""
from collections import deque
from statistics import median
import argparse
import io
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from mlx_vlm import load
from PIL import Image, ImageDraw

if __package__:
    from .road_perception import RoadPerception, FOCAL, HORIZON, CAMERA_HEIGHT
    from .drive import MODEL, REVISION
    from .recovery import ReverseRecovery
else:
    from road_perception import RoadPerception, FOCAL, HORIZON, CAMERA_HEIGHT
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


class CameraDriver:
    def __init__(self, model):
        self.model = model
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
                size = (480, 270) if index == 0 else (160, 90)
                xy = (0, 0) if index == 0 else ((index - 1) * 160, 270)
                sheet.paste(image.resize(size, Image.Resampling.BILINEAR), xy)
        answers = self.model.system_one(PROMPT, QUESTIONS, media=[sheet])["answers"]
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
        gap = cues["obstacleM"]
        target = {"proceed": 5., "follow": 3.4, "stop": 0.}[pace]
        reason = "clear"
        stop_gap = 6. + self.speed*.55 + self.speed**2/8
        if person["choice"] == "occupied" and (person["confidence"] >= .55 or (gap is not None and gap < 18)):
            target, reason = 0., "person in path"
        elif gap is not None and gap < stop_gap:
            target, reason = 0., "occupied stopping distance"
        elif pace == "stop":
            reason = "model stop"
        else:
            if person["choice"] == "nearby":
                target = min(target, 3.5)
            if gap is not None:
                target = min(target, max(0., (gap-6.)/2.))
        if target == 0:
            self.hold_until = time + .65
        elif time < self.hold_until:
            target, reason = 0., "confirm clearance"
        visual_steer = cues["steer"]
        if visual_steer is None:
            target = min(target, 2.3)
            visual_steer = {"straight": 0., "left": -.085, "right": .085}[steer]
        demand = 1.2*(target-self.speed) + .85
        forward = dict(gear="D", steer=round(visual_steer, 4),
                       throttle=round(min(.58, max(0., demand/5.6)), 4) if target else 0.,
                       brake=round(min(.85, max(0., -demand/7.)), 4) if target else .85)
        action, recovery = self.recovery.command(time, cameras, forward, self.model)
        self.last_action = action
        return action, {"answers": answers, "person": person, "camera": cues, "estimatedSpeedMps": self.speed, "targetMps": target,
                        "reason": reason, "recovery": recovery}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--seed", type=int, default=8421)
    parser.add_argument("--ticks", type=int, default=2400)
    args = parser.parse_args()
    path = snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.safetensors", "*.json", "*.jinja"])
    policy = CameraDriver(load(path)[0])
    env = Experiment(load_workers(args.manifest)[0])
    row = env.reset(seed=args.seed, origin="burnside", destination="nike", density="city",
                    cameras=CAMERAS, quality="studio", width=640, maxTicks=args.ticks)
    while not (row.terminated or row.truncated):
        frame = row.frame
        action, decision = policy.decide(row.observation, row.time)
        row = env.step(action, ticks=12)
        print(json.dumps(dict(episodeId=row.episode_id, frame=frame, acceptedThrough=row.frame,
                              command=action, **decision)), flush=True)


if __name__ == "__main__":
    main()
