"""Recover D1's actual pre-action inputs and native choices from a recorded commute."""

import argparse
import base64
import collections
import hashlib
import io
import json
import sys
import zipfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.road_scene import CODES
from drivers.local_vision.scene_view import draw_scene

HOLDOUTS = [
    (2400, 3400, "validation"),
    (4600, 5650, "test"),
    (7700, 8700, "validation"),
    (11300, 12400, "test"),
]
LOOKUP = np.full(256, 255, dtype=np.uint8)
for value, char in enumerate(CODES):
    LOOKUP[ord(char)] = value


def split_at(station):
    for low, high, split in HOLDOUTS:
        if min(abs(station - low), abs(station - high)) < 65:
            return None
        if low <= station < high:
            return split
    return "train"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def view(row, jpeg):
    if hashlib.sha256(jpeg).hexdigest() != row["inputSHA256"]:
        raise ValueError(f"Camera checksum mismatch at {row['observationFrame']}")
    scene = row["roadScene"]
    grid = LOOKUP[
        np.asarray(scene["surfaceRows"], dtype="S").view(np.uint8).reshape(len(scene["surfaceRows"]), -1)
    ]
    with Image.open(io.BytesIO(base64.b64decode(scene["groundTexturePng"]))) as source:
        texture = np.array(source.convert("RGB"))
    canvas = Image.new("RGB", (864, 360), (20, 27, 33))
    with Image.open(io.BytesIO(jpeg)) as image:
        canvas.paste(image.convert("RGB").resize((624, 264), Image.Resampling.BILINEAR), (0, 48))
    bird = Image.fromarray(draw_scene(grid, scene, texture=texture))
    canvas.paste(bird.resize((240, 360), Image.Resampling.BILINEAR), (624, 0))
    if hashlib.sha256(canvas.tobytes()).hexdigest() != row["modelViewSHA256"]:
        raise ValueError(f"Pre-decision image checksum mismatch at {row['observationFrame']}")
    encoded = io.BytesIO()
    canvas.save(encoded, format="PNG", compress_level=2)
    return encoded.getvalue()


def supervision(row, head, answer):
    """Score a hold explanation against the binding planner constraint when unambiguous."""
    if head == "priority":
        state = row["modelInput"]
        road = state["road"]
        reason = road["constraint"] or ""
        line = road["stopLineAheadM"]
        signal_near = road["signalForOurApproach"] in ("red", "amber") and line is not None and line < 35
        actor_blocks = (
            reason.startswith("yield to ")
            or reason.endswith(" conflicts with the forward path")
            or reason == "wait for opposing traffic before turning left"
        )
        if actor_blocks and not signal_near:
            return "road_user", "binding_constraint"
        if reason in ("stop at red signal", "stop at amber signal") and not any(
            "proceed" in a["conflictsWith"] for a in state["nearbyRoadUsers"]
        ):
            return "control", "binding_constraint"
    return answer["choice"], "demonstration"


def build(log, images, out):
    result = json.loads(log.with_suffix(".result.json").read_text())
    if (
        not result["final"]["atGoal"]
        or result["final"]["contacts"]["contacts"]
        or result["final"]["collisions"]
        or result["branchedFrom"]
    ):
        raise ValueError("Expected an uninterrupted contact-free demonstration")
    # Choose separated observations within each 100 m interval and question type.
    # Sampling by the pre-action image digest is independent of file ordering.
    buckets = collections.defaultdict(list)
    for row in read_rows(log):
        if "decisionInterval" in row:
            raise ValueError("Use training/d1/episodes.py for temporal recordings")
        frame = row["observationFrame"]
        station = row["operator"]["odometerM"]
        split = split_at(station)
        if not split:
            continue
        (head,) = row["modelQuery"]
        label = row["answers"][head]["choice"]
        if label not in row["modelQuery"][head]["criteria"]:
            raise ValueError(f"Invalid native choice at {frame}")
        if head == "maneuver" and label != row["roadScene"]["selected"]:
            continue
        buckets[(split, int(station // 100), head, label)].append((row["modelViewSHA256"], frame))
    selected, seen = {}, set()
    for (split, _, head, label), bucket in sorted(buckets.items()):
        frames = []
        for fingerprint, frame in sorted(bucket):
            if fingerprint in seen or any(abs(f - frame) < 120 for f in frames):
                continue
            frames.append(frame)
            seen.add(fingerprint)
            selected[frame] = split
            if len(frames) >= (3 if head == "priority" else 6):
                break
    out.mkdir(parents=True, exist_ok=False)
    counts = collections.defaultdict(collections.Counter)
    with ExitStack() as stack:
        archive = stack.enter_context(zipfile.ZipFile(images))
        files = {}
        for split in ("train", "validation", "test"):
            directory = out / split
            (directory / "images").mkdir(parents=True)
            files[split] = stack.enter_context((directory / "rows.jsonl").open("w"))
        for row in read_rows(log):
            frame = row["observationFrame"]
            split = selected.get(frame)
            if split is None:
                continue
            png = view(row, archive.read(f"{frame:07}.jpg"))
            path = f"images/{frame:07}.png"
            (out / split / path).write_bytes(png)
            (head,) = row["modelQuery"]
            answer = row["answers"][head]
            label, source = supervision(row, head, answer)
            native = dict(
                frame=frame,
                state=row["modelInput"],
                query=row["modelQuery"],
                image=path,
                pixels=row["modelViewSHA256"],
                label=label,
                source=source,
                teacher=answer["choice"],
                teacherDistribution=answer["probabilities"],
            )
            files[split].write(json.dumps(native, separators=(",", ":")) + "\n")
            counts[split][head] += 1
            if source == "binding_constraint":
                counts[split][source] += 1
                counts[split]["corrected"] += label != answer["choice"]
    manifest = dict(
        sourceSHA256=digest(log),
        cameraArchiveSHA256=digest(images),
        counts=counts,
        holdouts=HOLDOUTS,
        splitGuardM=65,
        labelSources=["recorded D1 choice", "unambiguous hold constraint"],
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("log", "images", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.log, args.images, args.out)
