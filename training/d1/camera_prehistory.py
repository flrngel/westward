"""Only supervise rolling decisions after one continuous second of past sensor observations."""

PAST_TICKS = 5
FRAME_STEP = 12


class CameraHistory:
    def __init__(self):
        self.last = None
        self.consecutive = 0

    def add(self, frame):
        if self.last is not None and frame <= self.last:
            raise ValueError("Camera frames must increase monotonically")
        self.consecutive = (
            self.consecutive + 1
            if self.last is not None and frame == self.last + FRAME_STEP
            else 1
        )
        self.last = frame
        return self.consecutive - 1
