"""Stream the exact pre-decision sensor packet and store the measured teacher future separately."""

from verified_teacher_plan import header
import gzip, hashlib, json
import numpy as np
from pathlib import Path
from drivers.local_vision.road_scene import CODES


def sensor_scalar(value):
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    raise TypeError(f"Unexpected camera field type {type(value).__name__}")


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
        text = (
            json.dumps(
                record, separators=(",", ":"), allow_nan=False, default=sensor_scalar
            )
            + "\n"
        )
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


def reuse_complete(
    corpus,
    out,
    seed,
    seconds,
    pacing,
    *,
    clock=None,
    odometry=None,
    inspect_lanes=None,
    queue_departure=None,
):
    """Accept a previously captured sensor stream only after verifying its paired labels and clock."""
    from teacher_queue_returns import sha
    from demonstration_seeds import SEEDS
    from collect_recorded_maneuvers import equal_bus
    from motion_preferences import source_windows

    if seed not in SEEDS:
        raise ValueError("Evaluation traffic excluded")
    d = out / str(seed)
    stamp = d / "complete.json"
    if not stamp.exists():
        return False
    card = json.loads(stamp.read_text())
    if clock is not None and card.get("instrumentClock") != clock:
        return False
    if odometry is not None and card.get("odometry") != odometry:
        return False
    ref = header(corpus, seed)
    trip = json.loads((corpus / f"{seed}-browser-receipt.json").read_text())
    src = corpus / f"{seed}-source.jsonl"
    capture = card.get("cameraArchive")
    with src.open("rb") as source:
        rows = sum(1 for l in source)
    if not (
        capture
        and (inspect_lanes is None or card.get("inspectLanes", False) == inspect_lanes)
        and (
            queue_departure is None
            or (card.get("queueDeparture") or "none") == queue_departure
        )
        and card["model"] is None
        and card["schedule"] == ref["coverage"]["tickMaskSHA256"]
        and card["source"]
        == ref["sourceTapeSHA256"]
        == trip["sourceTapeSHA256"]
        == sha(src)
        and trip["reachedGoal"]
        and not trip["incident"]
        and (ref["sampling"] == "full-commute-pedal-transitions-v1") == pacing
        and card["ticks"]
        == min(
            rows - 1,
            ref["stats"]["ticks"],
            5 * seconds if seconds else ref["stats"]["ticks"],
        )
    ):
        return False
    h = hashlib.sha256()
    count = 0
    last = -1
    with (
        gzip.open(d / "camera-choices.jsonl.gz", "rt") as obs,
        gzip.open(d / "teacher-motion.jsonl.gz", "rt") as labels,
        src.open() as original,
    ):
        current = None
        aligned = source_windows(original)
        for line, target in zip(obs, labels, strict=True):
            h.update(line.encode())
            q = json.loads(line)
            y = json.loads(target)
            fr = q["frame"]
            while current is None or current["frame"] < fr:
                current, arc = next(aligned)
            if (
                fr != current["frame"]
                or fr <= last
                or q["seed"] != seed
                or fr != y["frame"]
                or y["command"] != current["command"]
                or not equal_bus(y["bus"], current["bus"])
                or y["arc"] != arc
                or q["pixels"] != y["pixels"]
                or q["image"] != f"{fr:07}.png"
                or not (d / q["image"]).is_file()
            ):
                raise ValueError("Unmatched completed observation and physical label")
            count += 1
            last = fr
    if count != capture["count"] or h.hexdigest() != capture["sha256"]:
        raise ValueError("Incomplete captured camera stream")
    # Each consuming trainer separately verifies the RGB pixel digest for every
    # selected image; reuse does not skip that check or publish training labels.
    return True
