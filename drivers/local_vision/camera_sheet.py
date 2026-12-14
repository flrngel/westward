"""Shared layout for synchronized eight-camera observations."""

import cv2
import numpy as np


CAMERA_TILES = {
    "front-main": (0, 0, 640, 360),
    "front-wide": (640, 0, 320, 180),
    "front-narrow": (960, 0, 320, 180),
    "rear": (640, 180, 320, 180),
    "left-repeater": (960, 180, 320, 180),
    "left-pillar": (0, 360, 320, 180),
    "right-pillar": (320, 360, 320, 180),
    "right-repeater": (640, 360, 320, 180),
}


def pack_cameras(jpegs):
    """Build the recorder's RGB layout from a training worker's named camera frames."""
    sheet = np.zeros((540, 1280, 3), dtype=np.uint8)
    for name, (x, y, w, h) in CAMERA_TILES.items():
        image = cv2.imdecode(np.frombuffer(jpegs[name], dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Invalid {name} image")
        sheet[y : y + h, x : x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise RuntimeError("Camera assembly failed")
    return jpeg.tobytes()


def decode_camera_sheet(jpeg):
    sheet = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if sheet is None or sheet.shape[:2] != (540, 1280):
        raise ValueError("Incomplete synchronized eight-camera observation")
    return sheet


def tile_views(sheet):
    return {name: sheet[y : y + h, x : x + w] for name, (x, y, w, h) in CAMERA_TILES.items()}


def camera_views(jpeg):
    return tile_views(decode_camera_sheet(jpeg))
