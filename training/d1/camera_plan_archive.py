"""Stream the exact pre-decision sensor packet and store the measured teacher future separately."""

import gzip, hashlib, json
from pathlib import Path
from drivers.local_vision.road_scene import CODES


class CameraArchive:
    def __init__(self, folder, seed):
        self.folder = Path(folder)
        self.seed = seed
        self.frame = None
        self.last = -1
        self.input = gzip.open(
            folder / "camera-choices.jsonl.gz", "wt", compresslevel=3
        )
        self.labels = gzip.open(
            folder / "teacher-motion.jsonl.gz", "wt", compresslevel=3
        )
        self.n = 0
        self.digest = hashlib.sha256()

    def capture(self, state, query, scene, observation, grid, changing, media):
        if self.frame is None or self.frame <= self.last:
            raise ValueError("Multiple sensor snapshots for one teacher frame")
        rgb = hashlib.sha256(media.tobytes()).hexdigest()
        name = f"{self.frame:07}.png"
        media.save(self.folder / name, format="PNG", compress_level=2)
        record = dict(
            seed=self.seed,
            frame=self.frame,
            pixels=rgb,
            image=name,
            state=state,
            query=query,
            scene=scene,
            observation={
                k: observation[k]
                for k in ("vehicle", "vision", "surround", "routeEstimate")
            },
            surface=["".join(CODES[i] for i in row) for row in grid],
            changing=changing,
        )
        text = json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
        self.input.write(text)
        self.digest.update(text.encode())
        self.last = self.frame
        self.n += 1
        if self.n % 20 == 0:
            self.input.flush()
            self.labels.flush()

    def target(self, frame, arc, command, source_bus, actual_pixels):
        if self.last != frame:
            raise ValueError(
                "The observed model did not supply the current camera packet"
            )
        q = dict(
            frame=frame, arc=arc, command=command, bus=source_bus, pixels=actual_pixels
        )
        self.labels.write(json.dumps(q, separators=(",", ":"), allow_nan=False) + "\n")

    def close(self):
        self.input.close()
        self.labels.close()
