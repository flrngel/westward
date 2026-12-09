# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mlx-vlm==0.8.1", "pillow>=11", "opencv-python-headless==4.14.0.94", "onnxruntime>=1.20,<2"]
# [tool.uv]
# exclude-dependencies = ["opencv-python"]
# ///
"""Use local D1-2B and reconstructed onboard inputs to drive one training worker."""

import argparse
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.memory_pressure import require_headroom
from training.westward import Experiment, load_workers


def run(manifest, seed, ticks, checkpoint=None):
    require_headroom()
    import cv2
    from drivers.local_vision.direct_policy import SensorPolicy
    from drivers.local_vision.sensor_harness import CAMERA_TILES, pack_cameras

    cv2.setNumThreads(3)
    worker = Experiment(load_workers(manifest)[0])
    row = worker.reset(
        onboard=True,
        seed=seed,
        origin="burnside",
        destination="nike",
        routeIndex=2,
        quality="studio",
        cameras=list(CAMERA_TILES),
        width=640,
        maxTicks=ticks,
    )
    driver = SensorPolicy(row.itinerary, checkpoint=checkpoint)
    while not (row.terminated or row.truncated):
        require_headroom()
        action, choice, _, detail = driver.decide(pack_cameras(row.observation), row.instruments)
        first = row.frame
        row = worker.step(action, ticks=12)
        print(
            json.dumps(
                dict(
                    startFrame=first,
                    frame=row.frame,
                    decision=choice,
                    command=action,
                    modelInput=detail["modelInput"],
                    modelQuery=detail["modelQuery"],
                    modelViewSHA256=detail["modelViewSHA256"],
                    answers=detail["answers"],
                    decisionInterval=detail["decisionInterval"],
                    guard=detail["guard"],
                    roadScene=detail["roadScene"],
                    plannerState=detail["plannerState"],
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--seed", type=int, default=8421)
    parser.add_argument("--ticks", type=int, default=36000)
    parser.add_argument("--checkpoint", type=Path, help="Local MLX D1 checkpoint")
    args = parser.parse_args()
    run(args.manifest, args.seed, args.ticks, args.checkpoint)
