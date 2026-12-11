"""Restore the simulator and perception history from recorded, applied model decisions."""

import hashlib
import json
from collections import deque
from zipfile import ZipFile


def evidence_scalar(value):
    """Serialize NumPy perception flags without weakening the JSON schema."""
    import numpy as np
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    raise TypeError(f"Unsupported receipt value: {type(value).__qualname__}")


def first_difference(expected, actual, path="observation"):
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            return f"{path} keys {sorted(expected.keys() ^ actual.keys())}"
        for key in expected:
            if expected[key] != actual[key]:
                return first_difference(expected[key], actual[key], f"{path}.{key}")
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return f"{path} length {len(expected)} versus {len(actual)}"
        for i, (x, y) in enumerate(zip(expected, actual)):
            if x != y:
                return first_difference(x, y, f"{path}[{i}]")
    return f"{path}: {str(expected)[:100]} versus {str(actual)[:100]}"


def remember(recent, state):
    recent.append((state["simSeconds"], state["odometerM"]))
    while len(recent) > 1 and recent[1][0] <= state["simSeconds"] - 90:
        recent.popleft()


def restore(page, harness, parts, check_memory, policy_revision, stop=None):
    from drivers.local_vision.direct_policy import queue_hold

    frame, hold, recent = 0, False, deque()
    planner_state = None
    # The rolling checkpoint is written only after a real applied control
    # receipt. All source images and the full physical prefix are still
    # verified. Legacy recordings without a checkpoint use strict replay.
    from perception_state import load, install
    anchor = None
    for part in reversed(parts):
        path = part.with_suffix(".perception.json")
        if path.is_file():
            saved = load(path, policy_revision)
            if stop is None or saved["frame"] <= stop:
                anchor = saved
                break
    restored = False
    for part in parts:
        batch = []
        with part.with_suffix(".jsonl").open() as log, ZipFile(part.with_suffix(".inputs.zip")) as inputs:
            for line in log:
                if stop is not None and frame >= stop:
                    break
                check_memory()
                row = json.loads(line)
                state = row["operator"]
                if row["revision"] != policy_revision or row["observationFrame"] != frame:
                    raise ValueError(f"Checkpoint model or frame mismatch at {frame}")
                jpeg = inputs.read(f"{frame:07}.jpg")
                if hashlib.sha256(jpeg).hexdigest() != row["inputSHA256"]:
                    raise ValueError(f"Checkpoint camera mismatch at {frame}")
                recorded = row.get("observation", row["modelInput"])
                planner_state = row.get("plannerState")
                if anchor is not None and frame < anchor["frame"]:
                    packet = recorded
                    if state["frame"] == anchor["frame"]:
                        if anchor["imageSHA256"] != row["inputSHA256"]:
                            raise ValueError("Sensor checkpoint does not match its exposure")
                        install(harness, anchor)
                        restored = True
                else:
                    packet = harness.observe(jpeg, row["samples"])
                    observed = json.loads(json.dumps(packet, allow_nan=False, default=evidence_scalar))
                    expected = {k: recorded[k] for k in packet}
                    if observed != expected:
                        diff = first_difference(expected, observed)
                        raise ValueError(f"Checkpoint perception mismatch at {frame}: {diff}")
                if getattr(harness, "inertial_calibration", None) is not None:
                    harness.applied_rack_request = 450.0 * row["command"]["steer"]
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
    if anchor is not None and not restored:
        raise ValueError("Sensor checkpoint is outside the recorded controls")
    if stop is not None and frame != stop:
        raise ValueError(f"No recorded decision boundary at frame {stop}")
    return frame, hold, recent, planner_state


def initial_exposure(part, frame):
    """Use the actual recorded pre-action camera when forking an exact decision."""
    with part.with_suffix(".jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            if row["observationFrame"] == frame:
                break
        else:
            raise ValueError(f"No original exposure at frame {frame}")
    with ZipFile(part.with_suffix(".inputs.zip")) as inputs:
        jpeg = inputs.read(f"{frame:07}.jpg")
    if hashlib.sha256(jpeg).hexdigest() != row["inputSHA256"]:
        raise ValueError(f"Original camera mismatch at frame {frame}")
    return jpeg, row["samples"]


def signal_history_start(source, stop):
    """Keep the last 150 m of wheel travel, including any wait at the stop bar."""
    tail = deque()
    distance = 0.0
    with source.with_suffix(".jsonl").open() as log:
        for line in log:
            row = json.loads(line)
            frame = row["observationFrame"]
            if frame >= stop:
                break
            distance += sum(abs(sample["wheelSpeedMps"]) for sample in row["samples"]) / 60
            tail.append((frame, distance))
            while len(tail) > 1 and distance - tail[1][1] > 150:
                tail.popleft()
    return tail[0][0] if tail else stop


def branch_from(page, harness, source, stop, check_memory):
    """Replay accepted physics, rebuild the camera's approach-light history and warm object tracks.

    A policy comparison starts new track identities. It never copies the
    archived policy's scene or choices into the replacement model.
    """
    from drivers.local_vision.sensor_harness import camera_views

    approach = signal_history_start(source, stop)
    batch = []
    frame = 0
    with source.with_suffix(".jsonl").open() as log, ZipFile(source.with_suffix(".inputs.zip")) as archive:
        for line in log:
            if frame == stop:
                break
            check_memory()
            row = json.loads(line)
            s = row["operator"]
            if row["observationFrame"] != frame or s["frame"] > stop:
                raise ValueError(f"Invalid branch boundary at {frame}")
            if frame >= min(approach, stop - 180):
                image = archive.read(f"{frame:07}.jpg")
                if hashlib.sha256(image).hexdigest() != row["inputSHA256"]:
                    raise ValueError("Branch image mismatch")
            if frame >= stop - 180:
                harness.observe(image, row["samples"])
            else:
                for sample in row["samples"]:
                    if harness.started:
                        harness.route.integrate(sample)
                        harness.time += 1 / 60
                    harness.started = True
                speed = row["samples"][-1]["wheelSpeedMps"]
                # These stroke endpoints were measured in the mounted-camera
                # images. Preserve the visual localization history on a branch.
                markings = row.get("roadScene", {}).get("map", {}).get("markings", [])
                harness.route.register_paint(markings)
                harness.route.observe(speed)
                if frame >= approach:
                    # A far-side head can be clipped for an entire red phase.
                    # Reacquire its position from the original approach RGB.
                    harness.signals.update(camera_views(image), harness.route, harness.time, speed)
            batch.append(
                dict(
                    start=frame,
                    end=s["frame"],
                    odometerM=s["odometerM"],
                    speedMph=s["speedMph"],
                    command=row["command"],
                    collisions=s["collisions"],
                    peopleHit=s["contacts"]["peopleHit"],
                    episodeId=s["episodeId"],
                )
            )
            frame = s["frame"]
            if len(batch) == 32:
                page.evaluate("rows=>window.rec.replay(rows)", batch)
                batch.clear()
        if batch:
            page.evaluate("rows=>window.rec.replay(rows)", batch)
    if frame != stop:
        raise ValueError("Branch extends beyond source drive")
    return frame
