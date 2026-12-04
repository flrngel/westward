# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["datasets==5.2.0","pyarrow==26.0.1","opencv-python-headless==4.14.0.94","pillow==13.0.0","numpy==2.5.5","onnxruntime==1.32.0","huggingface_hub==2.5.0"]
# ///
"""Package joint maneuver/rack supervision and matched control-recognition tasks for Halo."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import cv2
from datasets import Dataset, DatasetDict, load_from_disk, Image, List
import pyarrow as pa
import pyarrow.parquet as pq

from build import FEATURES, digest, read_rows
from navigation_dataset import build as extract
from controls import control_groups, recognition_view, CODES
from drivers.local_vision.inkling_control import (
    CONTROL_QUESTION,
    joint_prompt,
    wheel_code,
)


def package(observations, log, controls, out):
    base = json.loads((observations / "manifest.json").read_text())
    if base["sources"].get(log.name) != digest(log):
        raise ValueError("Steering labels belong to another drive")
    racks = {
        r["observationFrame"]: wheel_code(r["command"]["steer"]) for r in read_rows(log)
    }
    intermediate = load_from_disk(str(observations / "halo"))
    provenance = defaultdict(list)
    for row in read_rows(observations / "provenance.jsonl"):
        provenance[row["split"]].append(row)
    counts = defaultdict(Counter)
    checks = defaultdict(Counter)
    panel = Counter()
    controls_seen = {}
    with ExitStack() as stack:
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=out)))
        paths = {s: temp / (s + ".parquet") for s in ("train", "validation", "test")}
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

        def add(s, row, proof):
            buffers[s].append(row)
            audit.write(json.dumps(proof) + "\n")
            counts[s][proof["task"]] += 1
            if len(buffers[s]) == 8:
                flush(s)

        for s in paths:
            ds = (
                intermediate[s]
                if s in intermediate
                else Dataset.from_parquet(
                    str(observations / "sealed" / "test.parquet"), cache_dir=str(temp)
                )
            )
            ds = ds.cast_column("images", List(Image(decode=False)))
            for row, proof in zip(ds, provenance[s], strict=True):
                media = row["images"][0]["bytes"]
                if hashlib.sha256(media).hexdigest() != proof["imageSHA256"]:
                    raise ValueError("Mismatched label order")
                rack = (
                    racks[proof["frame"]]
                    if proof["group"] == "nike8421"
                    else wheel_code(0.0)
                )
                row["messages"][0]["content"] = joint_prompt(
                    row["messages"][0]["content"]
                )
                row["messages"][1]["content"] += rack
                add(s, row, {**proof, "task": "drive", "rackCode": rack})
        for key, group, predictions in control_groups(controls):
            if not group:
                panel["discarded_invisible"] += 1
                continue
            panel["visually_verified_groups"] += 1
            for (record, jpeg), prediction in zip(group, predictions, strict=True):
                s = record["split"]
                answer = CODES[record["condition"]]
                media = recognition_view(jpeg)
                fingerprint = hashlib.sha256(media).hexdigest()
                old = controls_seen.setdefault(fingerprint, (s, answer))
                if old != (s, answer):
                    raise ValueError("Control input split or label collision")
                messages = [
                    {"role": "user", "content": CONTROL_QUESTION},
                    {"role": "assistant", "content": answer},
                ]
                add(
                    s,
                    {
                        "messages": messages,
                        "images": [{"bytes": media, "path": None}],
                        "reasoning_effort": "none",
                    },
                    {
                        "task": "recognize_control",
                        "split": s,
                        "imageSHA256": fingerprint,
                        "group": record["site"],
                        "label": record["condition"],
                        "source": "paired_renderer",
                        "distanceM": record["distance"],
                    },
                )
                checks[s][f"{record['condition']}/{prediction}"] += 1
        for s in paths:
            flush(s)
            writers[s].close()
        fit = DatasetDict(
            {
                s: Dataset.from_parquet(str(paths[s]), cache_dir=str(temp))
                for s in ("train", "validation")
            }
        )
        fit.save_to_disk(str(out / "halo"), max_shard_size="300MB")
        (out / "sealed").mkdir()
        shutil.copyfile(paths["test"], out / "sealed" / "test.parquet")
    shutil.copy(observations / "stop-check.json", out / "stop-check.json")
    result = {
        **base,
        "contract": "rgb-bus-navigation-joint-v2",
        "splits": {
            s: {**base["splits"][s], "rows": sum(n.values()), "tasks": n}
            for s, n in counts.items()
        },
        "controlArchiveSHA256": digest(controls),
        "controlInterventions": panel,
        "controlRecognitionCounts": checks,
        "files": {
            str(p.relative_to(out)): digest(p)
            for root in ("halo", "sealed")
            for p in sorted((out / root).rglob("*"))
            if p.is_file()
        },
    }
    (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("log", "stops", "controls", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--observations",
        type=Path,
        help="Reuse an existing verified navigation-only extraction",
    )
    a = p.parse_args()
    cv2.setNumThreads(3)
    if a.output.exists():
        p.error("Output exists")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as scratch:
        obs = a.observations or Path(scratch) / "observations"
        if a.observations is None:
            obs.mkdir()
            extract(a.log, a.stops, obs)
        elif json.loads((obs / "manifest.json").read_text())["sources"].get(
            a.stops.name
        ) != digest(a.stops):
            raise ValueError("Mismatched stop episodes")
        stage = Path(scratch) / "complete"
        stage.mkdir()
        result = package(obs, a.log, a.controls, stage)
        stage.rename(a.output)
        print(json.dumps(result["splits"], indent=2))
