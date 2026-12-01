"""Restore the simulator and perception history from recorded, applied model decisions."""

import hashlib
import json
from collections import deque
from zipfile import ZipFile


def remember(recent, state):
    recent.append((state["simSeconds"], state["odometerM"]))
    while len(recent) > 1 and recent[1][0] <= state["simSeconds"] - 90:
        recent.popleft()


def restore(page, harness, parts, check_memory):
    from drivers.local_vision.direct_policy import MODEL, REVISION, queue_hold

    frame, hold, recent = 0, False, deque()
    for part in parts:
        batch = []
        with part.with_suffix(".jsonl").open() as log, ZipFile(part.with_suffix(".inputs.zip")) as inputs:
            for line in log:
                check_memory()
                row = json.loads(line)
                state = row["operator"]
                if row["model"] != MODEL or row["revision"] != REVISION or row["observationFrame"] != frame:
                    raise ValueError(f"Checkpoint model or frame mismatch at {frame}")
                jpeg = inputs.read(f"{frame:07}.jpg")
                if hashlib.sha256(jpeg).hexdigest() != row["inputSHA256"]:
                    raise ValueError(f"Checkpoint camera mismatch at {frame}")
                packet = harness.observe(jpeg, row["samples"])
                if packet != {k: row["modelInput"][k] for k in packet}:
                    raise ValueError(f"Checkpoint perception mismatch at {frame}")
                speed = max(0.0, packet["vehicle"]["wheelSpeedMps"])
                vision = packet["vision"]
                closing = vision["closingMps"]
                lead_speed = max(0.0, speed - closing) if closing is not None else 0.0
                hold = queue_hold(hold, vision["frontGapM"], speed, lead_speed)
                batch.append(
                    dict(
                        start=frame,
                        end=state["frame"],
                        odometerM=state["odometerM"],
                        speedMph=state["speedMph"],
                        command=row["command"],
                        collisions=state["collisions"],
                        peopleHit=state["contacts"]["peopleHit"],
                        episodeId=state["episodeId"],
                    )
                )
                frame = state["frame"]
                remember(recent, state)
                if len(batch) == 32:
                    page.evaluate("rows => window.rec.replay(rows)", batch)
                    batch.clear()
            if batch:
                page.evaluate("rows => window.rec.replay(rows)", batch)
        print(f"Restored through frame {frame} from {part.name}", flush=True)
    return frame, hold, recent
