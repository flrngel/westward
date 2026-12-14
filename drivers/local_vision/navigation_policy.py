"""Model contract v2. Only RGB, vehicle instruments, and ordinary navigation cross this boundary."""

import json
import math
from collections import deque

import cv2
import numpy as np

from .camera_signal import observed_heads
from .front_objects import CLASSES, FrontObjects
from .onboard_signs import StopTrack, stop_faces
from .road_perception import paint_center
from .sensor_harness import decode_camera_sheet, tile_views
from .surround_scene import RIG

ACTIONS = {
    "A": "hold",
    "B": "approach_stop",
    "C": "creep",
    "D": "follow",
    "E": "proceed",
    "F": "ease_left",
    "G": "ease_right",
    "H": "reverse",
}
DESCRIPTION = (
    "Choose one driving intent. The upper mosaic is the current eight mounted cameras. "
    "The lower strip shows the front view 0.8 and 0.4 seconds ago, oldest on the left; a blank tile has no history. "
    "Distances are estimates in metres, x right, z forward. Lights may serve another approach. "
    "At a facing STOP, make a full stop before the sign or crosswalk, check crossing traffic, then go when clear. "
    "Reply with one letter: A hold/brake, B approach a stop, C creep, D follow or slow for traffic, "
    "E proceed, F ease left, G ease right, H reverse slowly.\n"
)


def basic_navigation(nav):
    turn = nav.get("nextTurn") or {}
    direction = turn.get("direction")
    if direction not in ("left", "right", "keep-left", "keep-right", "uturn", "exit"):
        direction = None
    distance = turn.get("distanceM")
    return {
        "limitMph": max(5, min(75, round(float(nav.get("limitMph") or 25) / 5) * 5)),
        "turn": direction,
        "turnDistanceM": max(0, round(distance / 25) * 25)
        if direction and distance is not None
        else None,
    }


def road_users(detector, cameras):
    board = np.full((640, 640, 3), 114, np.uint8)
    names = ("front-main", "front-wide", "left-pillar", "right-pillar")
    for i, name in enumerate(names):
        x, y = (i % 2) * 320, (i // 2) * 240
        board[y : y + 180, x : x + 320] = cv2.resize(cameras[name], (320, 180))
    users = []
    for (x, y, w, h), label, score in sorted(
        detector.boxes(board), key=lambda obj: -obj[2]
    ):
        if label not in CLASSES:
            continue
        col = int((x + w / 2) // 320)
        row = int((y + h / 2) // 240)
        if col not in (0, 1) or row not in (0, 1):
            continue
        x -= 320 * col
        y -= 240 * row
        if min(x, y) < 0 or x + w > 320 or y + h > 180:
            continue
        name = names[2 * row + col]
        spec = RIG[name]
        f = 160 / math.tan(math.radians(spec["hfov"] / 2))
        horizon = 90 + f * math.tan(math.radians(spec["pitch"]))
        if y + h <= horizon + 2:
            continue
        depth = spec["position"][1] * f / (y + h - horizon)
        lateral = (x + w / 2 - 160) * depth / f
        yaw = math.radians(spec["yaw"])
        right = depth * math.sin(yaw) + lateral * math.cos(yaw) - spec["position"][0]
        forward = depth * math.cos(yaw) - lateral * math.sin(yaw) + spec["position"][2]
        if math.hypot(right, forward) > 65:
            continue
        if any(
            obj["kind"] == CLASSES[label]
            and math.dist(obj["xzM"], (right, forward)) < max(1.4, depth * 0.12)
            for obj in users
        ):
            continue
        users.append(
            {
                "kind": CLASSES[label],
                "xzM": [round(right, 1), round(forward, 1)],
                "view": name,
                "confidence": round(score, 2),
            }
        )
    return sorted(users, key=lambda obj: math.hypot(*obj["xzM"]))[:8]


def signal_heads(cameras):
    return [
        {"aspect": h["aspect"], "xzM": h["at"], "views": sorted(h["boxes"])}
        for h in observed_heads(cameras)
    ][:8]


class NavigationObservation:
    def __init__(self, detector=None):
        self.detector = detector if detector is not None else FrontObjects()
        self.reset()

    def reset(self):
        self.track = StopTrack()
        self.frames = deque(maxlen=8)
        self.time = 0.0
        self.travel = 0.0
        self.started = False

    def update(self, jpeg, samples, navigation, emit=True):
        sheet = decode_camera_sheet(jpeg)
        cameras = tile_views(sheet)
        dt = len(samples) / 60 if self.started else 0
        self.time += dt
        if self.started:
            self.travel += sum(s["wheelSpeedMps"] for s in samples) / 60
        self.started = True
        bus = samples[-1]
        face = stop_faces(cameras)
        sign = self.track.update(face, self.travel, bus["wheelSpeedMps"], self.time, dt)
        front = cv2.resize(
            cameras["front-main"], (320, 180), interpolation=cv2.INTER_AREA
        )
        self.frames.append((self.time, front))
        if not emit:
            return None
        light = cv2.cvtColor(front, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        lane = paint_center(light, np.median(light[139:176, 132:188]), (0, 0))
        lane_info = (
            None
            if lane is None
            else {
                "offsetM": round(lane[0], 2),
                "headingDeg": round(math.degrees(math.atan(lane[1])), 1),
                "inlierFraction": round(float(lane[2]), 2),
            }
        )
        state = {
            "instruments": {
                k: bus[k]
                for k in (
                    "wheelSpeedMps",
                    "rackDeg",
                    "yawRateDegS",
                    "longitudinalAccelMps2",
                    "pitchDeg",
                    "gear",
                    "throttle",
                    "brake",
                )
            },
            "navigation": basic_navigation(navigation),
            "stopSign": sign,
            "signalHeads": signal_heads(cameras),
            "laneFromPaint": lane_info,
            "roadUsers": road_users(self.detector, cameras),
        }
        # Keep current RGB at native sensor resolution; resize once for the VLM.
        image = np.zeros((540, 864, 3), np.uint8)
        image[:365] = cv2.resize(sheet, (864, 365), interpolation=cv2.INTER_AREA)
        for i, age in enumerate((0.8, 0.4)):
            stamp, past = min(
                self.frames, key=lambda item: abs(self.time - age - item[0])
            )
            if abs(self.time - age - stamp) < 0.07:
                image[365:, i * 432 + 60 : i * 432 + 371] = cv2.resize(past, (311, 175))
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
            raise ValueError("Unable to encode model input")
        return (
            encoded.tobytes(),
            DESCRIPTION + json.dumps(state, separators=(",", ":"), allow_nan=False),
            state,
        )
