# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["datasets==5.2.0","pyarrow==26.0.1","opencv-python-headless==4.14.0.94","pillow==13.0.0","numpy==2.5.5","onnxruntime==1.32.0","huggingface_hub==2.5.0"]
# ///
"""Build the navigation-only temporal policy corpus from raw sensor recordings."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import cv2
from datasets import Dataset, DatasetDict
import pyarrow as pa
import pyarrow.parquet as pq

from build import FEATURES, digest, read_rows, split_at
from drivers.local_vision.navigation_policy import ACTIONS, NavigationObservation
from drivers.local_vision.memory_pressure import require_headroom

LETTERS = {action: key for key, action in ACTIONS.items()}
ARCHIVE_ACTIONS = {
    "yield": "hold",
    "approach_stop": "approach_stop",
    "creep": "creep",
    "slow_for_traffic": "follow",
    "follow": "follow",
    "approach_crosswalk": "follow",
    "approach_junction": "follow",
    "proceed": "proceed",
    "keep_right": "proceed",
    "ease_right": "ease_right",
    "change_right": "ease_right",
    "ease_left": "ease_left",
    "change_left": "ease_left",
    "back_off": "reverse",
}


def decisions(log):
    trace = []
    for r in read_rows(log):
        d1 = r["answers"].get("maneuver", {}).get("choice")
        action = r["roadScene"]["selected"]
        label = (
            ARCHIVE_ACTIONS.get(action)
            if d1 == action or (not d1 and action == "yield")
            else None
        )
        bus = r["samples"][-1]
        trace.append(
            (
                r["observationFrame"],
                split_at(r["operator"]["odometerM"]),
                label,
                "d1" if d1 else "safety_hold",
                abs(bus["wheelSpeedMps"]),
                bus["brake"] > 0.35,
            )
        )
    events = set()
    for i in range(1, len(trace)):
        if trace[i][1] == trace[i - 1][1] and (
            trace[i][2] != trace[i - 1][2] or trace[i][5] != trace[i - 1][5]
        ):
            events.update(range(max(0, i - 3), min(len(trace), i + 4)))
    keep = {}
    for i, (frame, split, label, source, speed, braking) in enumerate(trace):
        if not split or not label:
            continue
        stride = (
            20
            if speed < 0.15 and label == "hold"
            else 3
            if braking or label in ("creep", "approach_stop", "follow")
            else 8
        )
        if i in events or i % stride == 0:
            keep[frame] = (split, label, source, "event" if i in events else "interval")
    return keep


def build(log, stops, out):
    keep = decisions(log)
    print(f"Selected {len(keep)} archive decisions", flush=True)
    policy = NavigationObservation()
    counts = defaultdict(Counter)
    sources = defaultdict(Counter)
    duplicates = 0
    sign_stats = []
    seen = {}
    sample_counts = Counter()
    paths = {s: out / (s + ".parquet") for s in ("train", "validation", "test")}
    with ExitStack() as stack:
        audit = stack.enter_context((out / "provenance.jsonl").open("w"))
        writers = {
            s: stack.enter_context(
                pq.ParquetWriter(p, FEATURES.arrow_schema, compression="zstd")
            )
            for s, p in paths.items()
        }
        buffers = defaultdict(list)

        def flush(s):
            if buffers[s]:
                writers[s].write_table(
                    pa.Table.from_pylist(buffers[s], schema=FEATURES.arrow_schema)
                )
                buffers[s].clear()

        def add(sample, split, label, source, group, frame, kind):
            nonlocal duplicates
            media, prompt, _ = sample
            media_hash = hashlib.sha256(media).hexdigest()
            if media_hash in seen and seen[media_hash] != split:
                raise ValueError("Same model image across splits")
            key = hashlib.sha256(media + prompt.encode()).hexdigest()
            if key in seen:
                duplicates += 1
                return
            seen[key] = seen[media_hash] = split
            answer = LETTERS[label]
            buffers[split].append(
                {
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer},
                    ],
                    "images": [{"bytes": media, "path": None}],
                    "reasoning_effort": "none",
                }
            )
            counts[split][label] += 1
            sources[split][source] += 1
            sample_counts[kind] += 1
            audit.write(
                json.dumps(
                    dict(
                        split=split,
                        group=group,
                        frame=frame,
                        source=source,
                        label=label,
                        sampling=kind,
                        imageSHA256=media_hash,
                    )
                )
                + "\n"
            )
            if len(buffers[split]) == 8:
                flush(split)

        with zipfile.ZipFile(stops) as archive:
            for episode in json.loads(archive.read("episodes.json")):
                policy.reset()
                group = episode["site"]
                stats = {
                    "site": group,
                    "seed": episode["seed"],
                    "split": episode["split"],
                    "firstConfirmedM": None,
                    "sawFullStop": False,
                }
                # A matched camera exposure with just the STOP face removed checks false positives.
                from drivers.local_vision.onboard_signs import stop_faces
                from drivers.local_vision.sensor_harness import camera_views

                stats["maskedFaceDetected"] = bool(
                    stop_faces(camera_views(archive.read(group + "/masked.jpg")))
                )
                for row in episode["rows"]:
                    frame = row["frame"]
                    jpeg = archive.read(f"{group}/{frame}.jpg")
                    sample = policy.update(jpeg, row["samples"], row["nav"])
                    sign = sample[2]["stopSign"]["state"]
                    if sign == "approaching" and stats["firstConfirmedM"] is None:
                        stats["firstConfirmedM"] = round(
                            row["evaluation"]["distanceM"], 1
                        )
                    stats["sawFullStop"] |= sign == "stopped_check_traffic"
                    add(
                        sample,
                        episode["split"],
                        row["evaluation"]["label"],
                        "stop_episode",
                        group,
                        frame,
                        "5Hz_stop",
                    )
                sign_stats.append(stats)
        last_split = None
        with zipfile.ZipFile(log.with_suffix(".inputs.zip")) as archive:
            for i, r in enumerate(read_rows(log)):
                frame = r["observationFrame"]
                split = split_at(r["operator"]["odometerM"])
                if split != last_split:
                    policy.reset()
                    last_split = split
                if not split:
                    continue
                jpeg = archive.read(f"{frame:07}.jpg")
                if hashlib.sha256(jpeg).hexdigest() != r["inputSHA256"]:
                    raise ValueError(f"Camera checksum {frame}")
                wanted = keep.get(frame)
                sample = policy.update(
                    jpeg, r["samples"], r["modelInput"]["navigation"], emit=bool(wanted)
                )
                if wanted:
                    _, label, source, kind = wanted
                    add(sample, split, label, source, "nike8421", frame, kind)
                if i % 1000 == 0:
                    require_headroom()
                    print(f"Archive {i}/18496", flush=True)
        for s in paths:
            flush(s)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        ds = DatasetDict(
            {
                s: Dataset.from_parquet(str(paths[s]), cache_dir=temp)
                for s in ("train", "validation")
            }
        )
        ds.save_to_disk(str(out / "halo"), max_shard_size="300MB")
    paths["train"].unlink()
    paths["validation"].unlink()
    (out / "sealed").mkdir()
    paths["test"].rename(out / "sealed" / "test.parquet")
    (out / "stop-check.json").write_text(json.dumps(sign_stats, indent=2) + "\n")
    files = {
        str(p.relative_to(out)): digest(p)
        for root in ("halo", "sealed")
        for p in sorted((out / root).rglob("*"))
        if p.is_file()
    }
    manifest = {
        "schemaVersion": 2,
        "contract": "rgb-bus-navigation-v2",
        "sources": {
            p.name: digest(p) for p in (log, log.with_suffix(".inputs.zip"), stops)
        },
        "splits": {
            s: {
                "rows": sum(counts[s].values()),
                "actions": counts[s],
                "labelSources": sources[s],
            }
            for s in paths
        },
        "sampling": sample_counts,
        "duplicateInputsRemoved": duplicates,
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["splits"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("log", "stops", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(3)
    require_headroom()
    if args.output.exists():
        parser.error("Output exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=args.output.parent, prefix=".navigation-"))
    try:
        build(args.log, args.stops, stage)
        stage.rename(args.output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
