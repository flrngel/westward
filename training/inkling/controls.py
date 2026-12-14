"""Validate the rendered intervention at the intended sign or lamp before using an image label."""

from collections import defaultdict
import json
import zipfile

import cv2
import numpy as np
from drivers.local_vision.camera_signal import observed_heads
from drivers.local_vision.onboard_signs import stop_faces
from drivers.local_vision.sensor_harness import camera_views

CODES = {"present": "A", "absent": "B", "red": "C", "amber": "D", "green": "E"}


def recognition_view(jpeg):
    full = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    frame = np.zeros((540, 864, 3), np.uint8)
    frame[:365] = cv2.resize(full, (864, 365), interpolation=cv2.INTER_AREA)
    ok, image = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError("Encoding failed")
    return image.tobytes()


def visible_change(row, views, alternatives):
    for camera, (x, y) in row["projections"].items():
        box = np.s_[max(0, y - 4) : y + 5, max(0, x - 4) : x + 5]
        region = views[camera][box].astype(np.int16)
        if region.size == 0:
            continue
        diff = np.min(
            [np.max(np.abs(region - a[camera][box]), axis=2) for a in alternatives],
            axis=0,
        )
        if np.count_nonzero(diff > 42) >= 3:
            return True
    return False


def control_groups(path):
    with zipfile.ZipFile(path) as archive:
        groups = defaultdict(list)
        for row in json.loads(archive.read("controls.json")):
            groups[(row["site"], row["distance"], row["kind"])].append(row)
        for key, rows in groups.items():
            frames = [archive.read(r["file"]) for r in rows]
            views = [camera_views(j) for j in frames]
            if not all(
                visible_change(r, views[i], views[:i] + views[i + 1 :])
                for i, r in enumerate(rows)
            ):
                yield key, [], []
                continue
            checks = []
            for r, cam in zip(rows, views, strict=True):
                if r["kind"] == "sign":
                    pred = "present" if stop_faces(cam) else "absent"
                else:
                    phases = {
                        h["aspect"]
                        for h in observed_heads(cam)
                        if abs(h["bearingDeg"]) < 25
                        and ("front-main" in h["boxes"] or "front-narrow" in h["boxes"])
                    }
                    pred = next(iter(phases)) if len(phases) == 1 else "unknown"
                checks.append(pred)
            yield key, list(zip(rows, frames, strict=True)), checks
