# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy>=1.26", "opencv-python-headless==4.14.0.94", "huggingface-hub"]
# ///
"""A moving car can still stop before the bar. A lost green must not authorize entry."""

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drivers.local_vision.camera_signal import SIGNAL_CAMERAS, SignalReconstruction


def exposure(phase):
    cameras = {k: np.full((180, 320, 3), 180, np.uint8) for k in SIGNAL_CAMERAS}
    im = cameras["front-main"] = np.full((360, 640, 3), 180, np.uint8)
    # The far-side housing in our lane and a red housing off to the left.
    for x, light in ((382, phase), (75, "red")):
        if light is None:
            continue
        cv2.rectangle(im, (x - 10, 9), (x + 10, 58), (22, 24, 25), -1)
        for y, name, bgr in (
            (19, "red", (35, 42, 245)),
            (34, "amber", (18, 187, 250)),
            (48, "green", (115, 240, 30)),
        ):
            cv2.circle(im, (x, y), 5, bgr if name == light else (36, 42, 45), -1)
    return cameras


def main():
    route = SimpleNamespace(
        lights=[20.0, 100.0],
        station=19.5,
        x=0,
        z=19.5,
        heading=0,
        point=lambda station: np.array([0.0, station]),
    )
    reader = SignalReconstruction()
    approaching = reader.update(exposure("green"), route, 0, 1.0)
    assert len(approaching["heads"]) == 2 and approaching["observed"] == "green"
    assert not approaching["committed"]
    occluded = reader.update(exposure(None), route, 0.2, 0.0)
    assert occluded["aspect"] == "unknown" and not occluded["committed"]
    amber = reader.update(exposure("amber"), route, 0.4, 0.0)
    assert amber["observed"] == "amber" and not amber["committed"]
    assert reader.update(exposure("red"), route, 0.6, 0.0)["observed"] == "red"
    route.z = route.station = 20.5
    entered = reader.update(exposure("green"), route, 1.0, 2.0)
    assert entered["committed"] and entered["clearingIntersection"]
    route.z = route.station = 24.0
    next_bar = reader.update(exposure(None), route, 2.0, 3.0)
    assert next_bar["clearingIntersection"] and not next_bar["committed"]
    assert next_bar["mappedLineM"] == 76.0 and next_bar["aspect"] == "unknown"
    print("Verified approach association, green dropout, phase changes and entry across the stop line.")


if __name__ == "__main__":
    main()
