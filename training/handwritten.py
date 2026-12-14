# /// script
# requires-python = ">=3.10"
# dependencies = ["Pillow>=10"]
# ///
"""A camera-only lane-marking heuristic; edit policy() to try your own logic."""
from contextlib import nullcontext
import argparse
import io
from statistics import median

from PIL import Image
from recording import Recording
from westward import Experiment, load_workers


def policy(cameras):
    with Image.open(io.BytesIO(cameras["front-main"])) as image:
        image = image.convert("RGB").resize((160, 90))
    # Sample lane paint below the horizon. Widen the search toward the camera.
    offsets = []
    for y in range(55, 77, 3):
        span = round(1.8 * (y - 44))
        paint = []
        for x in range(80 - span, 81 + span):
            r, g, b = image.getpixel((x, y))
            if min(r, g, b) > 160 or (r > 160 and g > 125 and b < 0.72 * g):
                paint.append(x)
        left = [x for x in paint if x < 74]
        right = [x for x in paint if x > 86]
        if left and right:
            offsets.append((max(left) + min(right)) / 2 - 80)
    if not offsets:
        return {"steer": 0, "throttle": 0, "brake": 0.25}
    return {"steer": max(-0.3, min(0.3, median(offsets) / 50)), "throttle": 0.24, "brake": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--ticks", type=int, default=600, help="Episode time limit in physics ticks")
    parser.add_argument("--record", help="New directory for camera JPEGs and accepted frame/action records")
    args = parser.parse_args()
    env = Experiment(load_workers(args.manifest)[0])
    row = env.reset(seed=args.seed, maxTicks=args.ticks, width=160, quality="atlas")
    total = 0.0
    with Recording(args.record) if args.record else nullcontext() as recorder:
        if recorder:
            recorder.append(row)
        while not (row.terminated or row.truncated):
            action = policy(row.observation)
            row = env.step(action, ticks=6)
            if recorder:
                recorder.append(row, action)
            total += row.reward
    print(f"Episode {row.episode_id} | {row.frame} ticks | return {total:.3f} | {row.info.get('reason')}")
