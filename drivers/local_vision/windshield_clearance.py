"""Measure forward silhouettes even when the narrow lens acquires the vehicle later."""

import math
from collections import deque
from statistics import median

from .windshield_expansion import FOCAL, LENSES


def usable(b):
    return (
        b is not None
        and min(b[2:]) >= 7
        and min(b[0], b[1], 320 - b[0] - b[2], 180 - b[1] - b[3]) >= 2
    )


class SilhouetteHistory:
    def __init__(self):
        self.hist = {}

    def update(self, tracks, bus, now):
        self.hist = {k: q for k, q in self.hist.items() if 0 < now - q[-1][0] < 0.27}
        result = {}
        for a in tracks:
            body = a.get("body") or {}
            if (
                a["kind"] not in ("car", "truck", "bus")
                or a.get("cycleAmbiguous")
                or a.get("ageS", 1) > 0.03
                or body.get("occludedSide")
                or abs(bus["yawRateDegS"]) > 8
            ):
                self.hist.pop(a["id"], None)
                continue
            boxes = [(a.get("imageBoxes") or {}).get(k) for k in LENSES]
            if not usable(boxes[0]):
                continue
            b = boxes[0]
            ray = (b[0] + 0.5 * b[2] - 160) / FOCAL[0]
            width = b[2] / FOCAL[0]
            q = self.hist.setdefault(a["id"], deque(maxlen=8))
            if q and (
                now - q[-1][0] > 0.26
                or abs(ray - q[-1][1]) > max(0.018, 0.4 * width)
                or abs(math.log(b[2] / q[-1][2][0][2])) > 0.3
            ):
                q.clear()
            q.append((now, ray, [b, boxes[1] if usable(boxes[1]) else None]))
            c = body.get("center")
            if (
                len(q) < 4
                or now - q[0][0] < 0.59
                or not usable(boxes[1])
                or not c
                or not 5 < c[1] < 70
                or abs(c[0]) > max(4, 0.32 * c[1])
                or a.get("relativeForwardMps") is None
            ):
                continue
            ray2 = (boxes[1][0] + 0.5 * boxes[1][2] - 160) / FOCAL[1]
            width2 = boxes[1][2] / FOCAL[1]
            if (
                abs(ray - ray2) > max(0.014, 0.27 * min(width, width2))
                or abs(math.log(width / width2)) > 0.3
            ):
                continue
            rates = [[], [], [], []]
            for t, _, past in q:
                dt = now - t
                if dt < 0.39:
                    continue
                for j, old in enumerate(past):
                    if old:
                        for i in (0, 1):
                            rates[j * 2 + i].append(
                                math.log(boxes[j][2 + i] / old[2 + i]) / dt
                            )
            if not rates[0]:
                continue
            # A missing narrow-lens history has an explicit mask. Its measurement is
            # never presented as an independent second motion observation.
            n2 = len(rates[2])
            mm = [median(v) if v else 0.0 for v in rates]
            spreads = [max(v) - min(v) if v else 0.0 for v in rates]
            v = bus["wheelSpeedMps"]
            axis = abs(((body.get("axisDeg") or 0) + 90) % 180 - 90)
            result[a["id"]] = [
                v,
                a["relativeForwardMps"] + v,
                c[1],
                c[0],
                axis,
                a.get("relativeRightMps") or 0,
                abs(bus["yawRateDegS"]),
                bus["pitchDeg"],
                bus.get("longitudinalAccelMps2", 0),
                now - q[0][0],
                a["confidence"],
                body.get("boxIoU", 0),
                float(a["kind"] == "truck"),
                float(a["kind"] == "bus"),
                body.get("lengthM", 0),
                body.get("widthM", 0),
                a.get("stationaryObservedS", 0),
                ray,
                ray2,
                width,
                width2,
                b[3] / FOCAL[0],
                boxes[1][3] / FOCAL[1],
                *mm,
                *spreads,
                n2,
                len(rates[0]),
                b[1] + b[3],
                boxes[1][1] + boxes[1][3],
                v - c[1] * median(mm[:2]),
                abs(mm[1] - mm[0]),
            ]
        return result


def projected_extent(length, width, yaw_deg):
    yaw = math.radians(yaw_deg)
    return 0.5 * (abs(math.cos(yaw)) * length + abs(math.sin(yaw)) * width)


def sweep_features(x, actor):
    b = actor["footprint"]
    if (
        b.get("axisDeg") is None
        or not actor["forecast"]
        or actor.get("unimpededForecast")
        or actor.get("motionQuarterSeconds")
        or actor.get("forecastSource")
    ):
        return None
    cx, cz = b["center"]
    vx, vz = (p - q for p, q in zip(actor["forecast"][0], actor["at"]))
    near = cz - projected_extent(b["lengthM"], b["widthM"], b["axisDeg"])
    return [*x, cx, cz, vx, vz, near]
