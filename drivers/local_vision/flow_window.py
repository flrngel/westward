"""Predict near-term gap stability from past camera observations and ego motion."""

import json
from collections import deque
from pathlib import Path
from statistics import median

from drivers.local_vision.range_quality import probability

MODEL = None


def eligible(x):
    """Reserve a complete stop behind the current observation at 4 m/s²."""
    if not x:
        return False
    ego, gap = x[:2]
    return (
        ego > 2
        and 2.7 + 0.6 * ego + ego**2 / 8 < gap < 36
        and x[16] == 0
        and x[27] > 0.7
        and x[28] < 0.18
        and x[38] < 5.0
    )


def stable_motion(x):
    """At most one more exposure at the present speed. Never infer an empty lane."""
    global MODEL
    if not eligible(x):
        return False
    if MODEL is None:
        MODEL = json.loads(Path(__file__).with_suffix(".json").read_text())
    return probability(MODEL, x) >= MODEL["threshold"]


class FlowWindow:
    def __init__(self):
        self.rows = deque(maxlen=8)
        self.odo = 0.0

    def observe(self, bus, vision, tracks, bands):
        ego = bus["wheelSpeedMps"]
        gap = vision["frontGapM"]
        closing = vision["closingMps"]
        # The camera packet arrives every 12 samples of the 60 Hz bus.
        self.odo += 0.2 * ego
        main, wide = vision["mainLead"], vision["wideLead"]
        paired = bool(
            gap is not None and main and wide and abs(main["gapM"] - gap) < 1 and abs(wide["gapM"] - gap) < 1
        )
        lamps = bool(vision["rearBrakeFaces"] or vision["trackedRearPanel"])
        raw = min(vision["rangeSources"].values(), default=None)
        self.rows.append((self.odo, raw, closing, paired, lamps))
        if gap is None or closing is None or not 3.5 < gap < 50 or ego < 1.0 or lamps:
            return
        nearest = [obj for obj in (main, wide) if obj and abs(obj["gapM"] - gap) < 0.4]
        if any(obj["kind"] not in ("car", "truck", "bus") or obj.get("clippedSide") for obj in nearest):
            return
        owner = next((o["trackId"] for o in nearest if o.get("trackId") is not None), None)
        track = next((t for t in tracks if t["id"] == owner), {})
        body = track.get("body", {})
        x, z = body.get("center", (40, 100))
        surface = [b for b in bands if b["forwardRangeM"][0] < gap + 4]
        if not surface:
            return
        previous = list(self.rows)[:-1][::-1]
        rates = [
            (self.odo + gap - od - g) / (0.2 * i)
            for i, (od, g, *_) in enumerate(previous, 1)
            if g is not None
        ]
        slopes = [p[2] for p in previous if p[2] is not None]
        return [
            ego,
            gap,
            closing,
            ego - closing,
            gap / ego,
            (gap - 2.7) / ego,
            gap - ego * 0.6 - ego**2 / 9.0,
            int(paired),
            int(raw is not None),
            int(owner is not None),
            int(bool(main)),
            int(bool(wide)),
            abs(main["gapM"] - wide["gapM"]) if main and wide else 80,
            len(previous),
            len(rates),
            sum(p[3] for p in previous),
            sum(p[4] for p in previous),
            median(rates) if rates else -20,
            min(rates, default=-20),
            max(rates, default=50),
            rates[0] if rates else -20,
            rates[-1] if rates else -20,
            median(slopes) if slopes else 40,
            min(slopes, default=40),
            max(slopes, default=40),
            max((a["confidence"] for a in nearest), default=0),
            min((abs(a["rightM"]) for a in nearest), default=40),
            min(b["livePavementFraction"] for b in surface),
            max(b["occludedFraction"] for b in surface),
            body.get("cameraCount", 0),
            body.get("boxIoU", 0),
            abs(x),
            z - gap,
            abs((body.get("axisDeg", 0) + 90) % 180 - 90),
            track.get("relativeForwardMps") or 0.0,
            abs(track.get("relativeRightMps") or 0.0),
            min(2.0, track.get("stationaryObservedS", 0)),
            bus["pitchDeg"],
            abs(bus["yawRateDegS"]),
            bus["longitudinalAccelMps2"],
        ]
