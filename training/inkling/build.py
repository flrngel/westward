# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "datasets==5.2.0", "pyarrow==26.0.1", "opencv-python-headless==4.14.0.94",
#   "pillow==13.0.0", "numpy==2.5.5", "onnxruntime==1.32.0", "huggingface_hub==2.5.0",
# ]
# ///
"""Build a private, self-contained Halo driving dataset from a verified D1 commute."""

import argparse
import base64
import collections
import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, Features, Image as ImageFeature, List, Value
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.inkling_prompt import driving_prompt
from drivers.local_vision.road_scene import CODES
from drivers.local_vision.scene_view import draw_scene
from adjudicate import reference_labels
from forks import branches

FEATURES = Features(
    {
        "messages": List({"role": Value("string"), "content": Value("string")}),
        "images": List(ImageFeature()),
        "reasoning_effort": Value("string"),
    }
)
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
        np.asarray(scene["surfaceRows"], dtype="S")
        .view(np.uint8)
        .reshape(len(scene["surfaceRows"]), -1)
    ]
    with Image.open(io.BytesIO(base64.b64decode(scene["groundTexturePng"]))) as source:
        texture = np.array(source.convert("RGB"))
    canvas = Image.new("RGB", (864, 360), (20, 27, 33))
    with Image.open(io.BytesIO(jpeg)) as image:
        canvas.paste(
            image.convert("RGB").resize((624, 264), Image.Resampling.BILINEAR), (0, 48)
        )
    bird = Image.fromarray(draw_scene(grid, scene, texture=texture))
    canvas.paste(bird.resize((240, 360), Image.Resampling.BILINEAR), (624, 0))
    if hashlib.sha256(canvas.tobytes()).hexdigest() != row["modelViewSHA256"]:
        raise ValueError(
            f"Pre-decision image checksum mismatch at {row['observationFrame']}"
        )
    encoded = io.BytesIO()
    canvas.save(encoded, format="PNG", compress_level=2)
    return encoded.getvalue()


def select(path, physics):
    counts = collections.Counter()
    buckets = collections.defaultdict(list)
    previous = None

    def consider(row, future=None):
        teacher = row["answers"].get("maneuver", {}).get("choice")
        scene = row["roadScene"]
        frame = row["observationFrame"]
        station = row["operator"]["odometerM"]
        choices = row["modelInput"]["feasiblePaths"]
        if len(choices) < 2 or not teacher:
            counts["forced_or_no_decision"] += 1
            return
        if teacher not in choices or scene["selected"] != teacher:
            counts["overridden_or_invalid"] += 1
            return
        split = split_at(station)
        if not split:
            counts["split_boundary"] += 1
            return
        review = physics.get(str(frame)) or reference_labels(row, future, teacher)
        label = review["action"] if review else teacher
        source = review["kind"] if review else "d1_demonstration"
        entry = (
            frame,
            row["modelViewSHA256"],
            label,
            teacher,
            source,
            split,
            round(station, 2),
            review,
        )
        buckets[(split, int(station // 100), label, source)].append(entry)

    for row in read_rows(path):
        counts["source_decisions"] += 1
        if row.get("operatorReference"):
            if previous:
                consider(previous, row["operatorReference"])
            previous = row
        else:
            consider(row)
    if previous:
        consider(previous)
    chosen, seen = {}, set()
    for key in sorted(buckets, key=lambda k: (k[3] != "physics_branch", k)):
        bucket = buckets[key]
        # Keep distinct control intervals, favor disagreements and rare maneuvers.
        group = []
        for entry in sorted(bucket, key=lambda e: (e[2] == e[3], e[1])):
            frame, fingerprint = entry[:2]
            if fingerprint in seen or any(abs(frame - f) < 120 for f in group):
                continue
            chosen[frame] = entry
            seen.add(fingerprint)
            group.append(frame)
            if len(group) >= (5 if key[2] == "proceed" else 8):
                break
    counts["thinned_or_duplicate"] = sum(map(len, buckets.values())) - len(chosen)
    return chosen, counts


def build(log, archive, result, output):
    run = json.loads(result.read_text())
    if (
        not run["final"]["atGoal"]
        or run["final"]["collisions"]
        or run["final"]["contacts"]["contacts"]
        or run["branchedFrom"]
    ):
        raise ValueError(
            "Expected an unbranched, completed, contact-free demonstration"
        )
    if (run["seed"], run["routeIndex"], run["trafficDensity"]) != (8421, 2, "moderate"):
        raise ValueError(
            "The branch evaluator is calibrated for the recorded moderate-traffic Burnside commute"
        )
    physics = branches(read_rows(log))
    (output / "branches.json").write_text(json.dumps(physics, indent=2) + "\n")
    chosen, counts = select(log, physics["labels"])
    for name in ["fit", "sealed"]:
        (output / name).mkdir()
    paths = {
        "train": output / "fit" / "train.parquet",
        "validation": output / "fit" / "validation.parquet",
        "test": output / "sealed" / "test.parquet",
    }
    hist, sources, corrections = (
        collections.defaultdict(collections.Counter) for _ in range(3)
    )
    schema = FEATURES.arrow_schema
    with contextlib.ExitStack() as stack:
        archive_in = stack.enter_context(zipfile.ZipFile(archive))
        audit = stack.enter_context((output / "provenance.jsonl").open("w"))
        writers = {
            split: stack.enter_context(
                pq.ParquetWriter(path, schema, compression="zstd")
            )
            for split, path in paths.items()
        }
        buffers = {split: [] for split in paths}

        def flush(split):
            if buffers[split]:
                writers[split].write_table(
                    pa.Table.from_pylist(buffers[split], schema=schema)
                )
                buffers[split].clear()

        for row in read_rows(log):
            frame = row["observationFrame"]
            if frame not in chosen:
                continue
            _, fingerprint, label, teacher, source, split, station, review = chosen[
                frame
            ]
            png = view(row, archive_in.read(f"{frame:07}.jpg"))
            prompt, choices = driving_prompt(row["modelInput"], fingerprint)
            answer = next(letter for letter, name in choices.items() if name == label)
            buffers[split].append(
                {
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer},
                    ],
                    "images": [{"bytes": png, "path": None}],
                    "reasoning_effort": "none",
                }
            )
            audit.write(
                json.dumps(
                    dict(
                        frame=frame,
                        split=split,
                        stationM=station,
                        pixelsSHA256=fingerprint,
                        action=label,
                        teacher=teacher,
                        source=source,
                        answer=answer,
                        review=review,
                    )
                )
                + "\n"
            )
            hist[split][label] += 1
            sources[split][source] += 1
            corrections[split]["changed" if label != teacher else "unchanged"] += 1
            if len(buffers[split]) == 8:
                flush(split)
        for split in paths:
            flush(split)
    for split, path in paths.items():
        if not hist[split] or pq.ParquetFile(path).metadata.num_rows != sum(
            hist[split].values()
        ):
            raise ValueError(f"Incomplete {split} split")
    # Halo's local-directory loader expects a memory-mapped DatasetDict.
    # Upload only this train/validation directory. The sealed test stays on the Mac.
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        corpus = DatasetDict(
            {
                s: Dataset.from_parquet(str(paths[s]), cache_dir=tmp)
                for s in ("train", "validation")
            }
        )
        corpus.save_to_disk(str(output / "halo"))
    for split in ("train", "validation"):
        paths[split].unlink()
    (output / "fit").rmdir()

    def stored_files(folder):
        return {
            str(p.relative_to(output)): digest(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }

    manifest = {
        "schemaVersion": 1,
        "simulatorVersion": run["simulatorVersion"],
        "seed": run["seed"],
        "routeIndex": run["routeIndex"],
        "model": run["policy"],
        "teacherRevision": run["policyRevision"],
        "sourceSHA256": {p.name: digest(p) for p in (log, archive, result)},
        "filterCounts": counts,
        "splits": {
            s: {
                "rows": sum(hist[s].values()),
                "actions": hist[s],
                "sources": sources[s],
                "labelChanges": corrections[s],
            }
            for s in paths
        },
        "files": {**stored_files(output / "halo"), **stored_files(output / "sealed")},
        "physics": {
            "attempts": physics["evaluated"],
            "adjudicated": len(physics["labels"]),
            "sha256": digest(output / "branches.json"),
        },
        "provenanceSHA256": digest(output / "provenance.jsonl"),
        "splitGuardM": 65,
        "holdoutIntervalsM": HOLDOUTS,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "log",
        type=Path,
        help="Source .jsonl with matching .inputs.zip and .result.json",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=args.output.parent, prefix=".build-"))
    try:
        data = build(
            args.log,
            args.log.with_suffix(".inputs.zip"),
            args.log.with_suffix(".result.json"),
            stage,
        )
        stage.rename(args.output)
        print(json.dumps(data["splits"], indent=2))
    finally:
        if stage.exists():
            shutil.rmtree(stage)
