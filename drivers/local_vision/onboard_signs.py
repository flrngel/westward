"""Detect a facing roadside STOP face from red octagon and lettering in calibrated cameras."""

import math

import cv2
import numpy as np

from .surround_scene import RIG


def stop_faces(cameras):
    found = []
    for name in ("front-main", "front-narrow", "front-wide"):
        image = cameras[name]
        h, w = image.shape[:2]
        spec = RIG[name]
        focal = w / (2 * math.tan(math.radians(spec["hfov"] / 2)))
        hsv = cv2.cvtColor(image[: int(0.70 * h)], cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(hsv)
        red = (((hue < 10) | (hue > 171)) & (sat > 95) & (val > 100)).astype("uint8")
        contours, _ = cv2.findContours(
            cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8)),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if (
                min(bw, bh) < 6
                or not 0.65 <= bw / bh <= 1.24
                or y < 1
                or x < 1
                or x + bw >= w
                or y + bh >= 0.70 * h
            ):
                continue
            z = 0.78 * focal / bh
            right = (x + bw / 2 - w / 2) * z / focal - spec["position"][0]
            if not 0.8 <= right <= 12 or not 1.5 < z < 58:
                continue
            # The sign center is above the camera. Reject tail lamps below the horizon.
            if (y + bh / 2) > h / 2 + 0.012 * h:
                continue
            fill = cv2.contourArea(contour) / (bw * bh)
            if not 0.52 < fill < 0.94:
                continue
            crop = hsv[y : y + bh, x : x + bw]
            white = (crop[:, :, 1] < 100) & (crop[:, :, 2] > 120)
            core = white[
                int(0.30 * bh) : max(int(0.70 * bh), 3),
                int(0.15 * bw) : max(int(0.85 * bw), 3),
            ]
            if core.size == 0 or not 0.06 <= core.mean() <= 0.72:
                continue
            poly = cv2.approxPolyDP(contour, 0.038 * cv2.arcLength(contour, True), True)
            if len(poly) < 5 or len(poly) > 10:
                continue
            found.append(
                {
                    "camera": name,
                    "rightM": round(right, 1),
                    "forwardM": round(z + spec["position"][2], 1),
                    "heightPx": bh,
                    "box": [x, y, bw, bh],
                }
            )
    return found


class StopTrack:
    def __init__(self):
        self.station = None
        self.stopped = 0.0
        self.last_seen = -100.0
        self.previous = None
        self.served = False

    def update(self, faces, distance, speed, now, dt):
        # Match across cameras in vehicle coordinates and use recent motion to
        # retain the obligation once a close sign leaves the windshield.
        best = None
        for face in sorted(faces, key=lambda f: -f["heightPx"]):
            z = face["forwardM"]
            grouped = any(
                other["camera"] != face["camera"]
                and abs(other["forwardM"] - z) < max(2, 0.25 * z)
                and abs(other["rightM"] - face["rightM"]) < 2
                for other in faces
            )
            repeated = (
                self.previous
                and now - self.previous[0] < 0.5
                and abs(distance + z - self.previous[1]) < max(2, 0.18 * z)
            )
            if grouped or repeated:
                best = face
                break
        if faces:
            largest = max(faces, key=lambda f: f["heightPx"])
            self.previous = (now, distance + largest["forwardM"])
        if best:
            measured = distance + best["forwardM"]
            if self.station is None or abs(self.station - measured) > max(
                7, best["forwardM"] * 0.4
            ):
                self.station = measured
                self.stopped = 0.0
                self.served = False
            else:
                self.station = 0.65 * self.station + 0.35 * measured
            self.last_seen = now
        if self.station is None:
            return {"state": "unconfirmed" if faces else "unobserved"}
        ahead = self.station - distance
        if ahead < -3 or (now - self.last_seen > 3 and ahead > 9):
            self.__init__()
            return {"state": "unobserved"}
        if not self.served:
            self.stopped = (
                self.stopped + dt if -1 < ahead < 7 and abs(speed) < 0.15 else 0.0
            )
            self.served = self.stopped >= 0.8
        return {
            "state": "stopped_check_traffic" if self.served else "approaching",
            "signAheadM": round(ahead, 1),
            "seenNow": bool(best),
            "stationarySeconds": round(self.stopped, 1),
        }
