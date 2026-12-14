"""Optional operator-only early stopping for candidate training runs."""

import hashlib
import json
from bisect import bisect_right
from pathlib import Path

SCHEMA = "westward-nike-screen-1"
REASON = "Training screen stopped after consecutive late splits"


class PaceScreen:
    def __init__(self, path, seconds):
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        self.digest = hashlib.sha256(raw).hexdigest()
        if (
            data["schema"] != SCHEMA
            or data["seconds"] != seconds
            or data["routeIndex"] != 2
            or data["trafficDensity"] != "moderate"
            or "61583" in data["sources"]
        ):
            raise ValueError("Incompatible route, traffic or time limit for pace screen")
        self.frames = data["checkFrames"]
        self.remaining = data["remainingM"]
        if (
            len(self.frames) != len(self.remaining)
            or len(self.frames) < 2
            or any(type(f) is not int or not 0 < f < 60 * seconds for f in self.frames)
            or any(not 0 < r < 15000 for r in self.remaining)
            or any(a >= b for a, b in zip(self.frames, self.frames[1:]))
            or any(a <= b for a, b in zip(self.remaining, self.remaining[1:]))
        ):
            raise ValueError("Corrupt pace screen")
        self.index = 0
        self.previous = None
        self.missed = None
        self.minimum = float("inf")

    def observe(self, state):
        if state["trafficDensity"] != "moderate":
            raise ValueError("Only moderate traffic was calibrated")
        frame = state["frame"]
        self.minimum = min(self.minimum, state["remainingM"])
        # On session restoration, only count checkpoints seen in this segment.
        if self.index == 0 and frame > 12:
            self.index = bisect_right(self.frames, frame - 12)
        if self.index >= len(self.frames) or frame < self.frames[self.index]:
            return False
        limit = self.remaining[self.index]
        current = {"frame": frame, "bestRemainingM": self.minimum, "requiredRemainingM": limit}
        self.index += 1
        if self.minimum <= limit:
            self.previous = None
        elif self.previous is not None:
            self.missed = [self.previous, current]
            return True
        else:
            self.previous = current
        return False

    def summary(self):
        return {"sha256": self.digest, "missed": self.missed}
