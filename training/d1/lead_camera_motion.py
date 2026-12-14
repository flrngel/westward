"""Estimate motion from successive forward-camera vehicle boxes and measured wheel travel."""

import math
from collections import deque
import numpy as np


class ForwardHistory:
    def __init__(self):
        self.history = deque(maxlen=11)
        self.odo = 0.0

    def update(self, now, vision, bus):
        speed = bus["wheelSpeedMps"]
        if self.history:
            dt = now - self.history[-1][0]
            if not 0.16 <= dt <= 0.25:
                self.history.clear()
            else:
                self.odo += dt * 0.5 * (self.history[-1][1] + speed)
        pair = [vision.get("mainLead"), vision.get("wideLead")]
        self.history.append((now, speed, self.odo, pair))
        gap = vision.get("frontGapM")
        closing = vision.get("closingMps")
        if (
            gap is None
            or closing is None
            or not 6 < gap < 65
            or not 2 <= speed <= 20
            or bus["gear"] != "D"
            or abs(bus["yawRateDegS"]) > 7
            or vision.get("rearBrakeFaces")
            or vision.get("trackedRearPanel")
            or vision.get("provisionalRange")
            or not vision.get("rangeObserved")
            or len(self.history) < 4
        ):
            return
        tracks = []
        for idx, cur in enumerate(pair):
            if not (
                cur
                and cur["kind"] in ("car", "bus", "truck")
                and cur.get("inPath")
                and not cur.get("clippedSide")
                and abs(cur["gapM"] - gap) < max(1.8, 0.08 * gap)
            ):
                continue
            if abs(cur["rightM"]) > 2.25:
                continue
            hs = []
            prev = cur
            for t, v, odo, items in reversed(self.history):
                old = items[idx]
                if (
                    not old
                    or old["kind"] != cur["kind"]
                    or not old["inPath"]
                    or old.get("clippedSide")
                ):
                    break
                a, b = prev["imageBox"], old["imageBox"]
                if (
                    min(*a[2:], *b[2:]) <= 1
                    or abs(old["rightM"] - prev["rightM"]) > 1.8
                    or max(abs(math.log(a[i] / b[i])) for i in (2, 3)) > 0.3
                ):
                    break
                if (
                    prev.get("trackId") is not None
                    and old.get("trackId") is not None
                    and old["trackId"] != prev["trackId"]
                ):
                    break
                if (
                    abs(a[0] + a[2] / 2 - b[0] - b[2] / 2) > 0.45 * min(a[2], b[2]) + 2
                    or abs(old["gapM"] - prev["gapM"]) > 7
                ):
                    break
                if t < now - 0.48:
                    dt = now - t
                    ds = self.odo - odo
                    d = max(0.0, gap + 3.8)
                    hs.append(
                        [
                            (ds + cur["gapM"] - old["gapM"]) / dt,
                            (ds + d * (1 - cur["imageBox"][2] / b[2])) / dt,
                            (ds + d * (1 - cur["imageBox"][3] / b[3])) / dt,
                        ]
                    )
                prev = old
            if hs:
                h = np.array(hs)
                tracks.append(
                    (
                        len(hs),
                        idx,
                        [
                            *np.clip(np.median(h, axis=0), -15, 40),
                            *np.clip(np.ptp(h, axis=0), 0, 45),
                            float(cur.get("confidence", 0)),
                            abs(cur["rightM"]),
                            *cur["imageBox"][2:],
                            int(cur.get("trackId") is not None),
                        ],
                    )
                )
        if not tracks:
            return
        n, idx, val = max(tracks, key=lambda t: (t[0], -t[1]))
        return np.asarray(
            [
                max(0, speed - closing),
                speed,
                gap,
                bus["longitudinalAccelMps2"],
                abs(bus["yawRateDegS"]),
                bus["pitchDeg"],
                n,
                idx,
                len(tracks),
                abs(pair[0]["gapM"] - pair[1]["gapM"]) if all(pair) else 70,
                *val,
            ],
            dtype="f4",
        )
