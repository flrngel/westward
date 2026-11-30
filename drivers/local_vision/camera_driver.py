# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mlx-vlm==0.8.1", "pillow>=11"]
# ///
"""Drive an experiment using four camera images. Emit each accepted gear and decision."""
import argparse
import io
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from mlx_vlm import load
from PIL import Image

if __package__:
    from .drive import MODEL, REVISION
    from .recovery import ReverseRecovery
else:
    from drive import MODEL, REVISION
    from recovery import ReverseRecovery

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
from westward import Experiment, load_workers

CAMERAS = ("front-main", "left-pillar", "rear", "right-pillar")
QUESTIONS = {
    "pace": {"type": "choice", "instructions": "Choose the immediate driving action for the camera car. Judge obstacles or traffic signals in its own travel lane in the forward image.", "criteria": {
        "proceed": "The forward lane is open for acceleration or normal forward travel.",
        "follow": "A lead vehicle is moving ahead in our travel lane. Approach at a slower pace.",
        "stop": "An immediate stationary obstacle, crossing person, or applicable red light requires braking and waiting."}},
    "steering": {"type": "choice", "instructions": "Use the stripes and road edges in the forward camera to keep the car in its current lane. Choose a small steering correction only if needed.", "criteria": {
        "straight": "The lane ahead continues straight and is centered in the forward view.",
        "left": "The travel lane in the forward view bends or lies to our left. Steer slightly left.",
        "right": "The travel lane in the forward view bends or lies to our right. Steer slightly right."}},
}
PROMPT = ("You are controlling a simulated car. The large top image is the forward windshield view; "
          "the three small images along the bottom are left, rear, and right cameras. Use only these camera pixels.")


class CameraDriver:
    def __init__(self, model):
        self.model = model
        self.recovery = ReverseRecovery()

    def decide(self, cameras, time):
        sheet = Image.new("RGB", (480, 360))
        for index, name in enumerate(CAMERAS):
            with Image.open(io.BytesIO(cameras[name])) as image:
                size = (480, 270) if index == 0 else (160, 90)
                xy = (0, 0) if index == 0 else ((index - 1) * 160, 270)
                sheet.paste(image.resize(size, Image.Resampling.BILINEAR), xy)
        answers = self.model.system_one(PROMPT, QUESTIONS, media=[sheet])["answers"]
        pace, steer = answers["pace"]["choice"], answers["steering"]["choice"]
        forward = dict(gear="D", steer={"straight": 0, "left": -.085, "right": .085}[steer],
                       throttle={"proceed": .42, "follow": .18, "stop": 0}[pace], brake=.7 if pace == "stop" else 0)
        action, recovery = self.recovery.command(time, cameras, forward, self.model)
        return action, {"answers": answers, "recovery": recovery}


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
        row = env.step(action, ticks=30)
        print(json.dumps(dict(episodeId=row.episode_id, frame=frame, acceptedThrough=row.frame,
                              command=action, **decision)), flush=True)


if __name__ == "__main__":
    main()
