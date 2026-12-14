# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pyarrow==26.0.1","pillow>=11","opencv-python-headless>=4.8,<5","onnxruntime>=1.20,<2","huggingface_hub","numpy"]
# ///
"""Score the local model on every geographically held-out control exposure."""

import argparse
import hashlib
import zipfile
from collections import Counter
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.inkling_control import CONTROL_QUESTION
from drivers.local_vision.inkling_worker import (
    d1_control_choice,
    d1_model,
    mini_choice,
    model_arguments,
    model_endpoint,
)
from drivers.local_vision.memory_pressure import require_headroom


def reconstructed_controls(archive_path):
    from controls import recognition_view
    from drivers.local_vision.navigation_policy import signal_heads
    from drivers.local_vision.onboard_signs import StopTrack, stop_faces
    from drivers.local_vision.sensor_harness import camera_views

    # Join on the input pixels. File names, site types and phase annotations
    # never reach the estimator. Independent exposures have no prior track.
    estimates = {}
    with zipfile.ZipFile(archive_path) as archive:
        for path in archive.namelist():
            if not path.endswith(".jpg"):
                continue
            jpeg = archive.read(path)
            fingerprint = hashlib.sha256(recognition_view(jpeg)).hexdigest()
            cameras = camera_views(jpeg)
            estimates[fingerprint] = {
                "stopSign": StopTrack().update(stop_faces(cameras), 0.0, 0.0, 0.0, 0.0),
                "signalHeads": signal_heads(cameras),
            }
    return estimates


def score(args, url):
    model = d1_model(args.d1_dir) if args.model == "d1" else None
    counts = Counter()
    estimates = (
        reconstructed_controls(args.camera_archive) if args.camera_archive else None
    )
    with (args.bundle / "provenance.jsonl").open() as audit:
        proof = (json.loads(line) for line in audit)
        proof = (entry for entry in proof if entry["split"] == "test")
        source = pq.ParquetFile(args.bundle / "sealed/test.parquet")
        rows = (
            row
            for batch in source.iter_batches(batch_size=8)
            for row in batch.to_pylist()
        )
        for row, entry in zip(rows, proof, strict=True):
            if entry["task"] != "recognize_control":
                continue
            require_headroom()
            prompt, label = (m["content"] for m in row["messages"])
            if prompt != CONTROL_QUESTION:
                raise ValueError("Unexpected control question")
            media = row["images"][0]["bytes"]
            if estimates is not None:
                evidence = estimates[hashlib.sha256(media).hexdigest()]
                prompt += "\nCamera-derived estimates for this exposure: " + json.dumps(
                    evidence, separators=(",", ":")
                )
            chosen = (
                mini_choice(url, media, prompt, True)
                if model is None
                else d1_control_choice(model, media, prompt)
            )
            counts[(label, chosen)] += 1
    total = sum(counts.values())
    if not total:
        raise ValueError("No held-out control exposures")
    return dict(
        model=args.model,
        input="camera_and_reconstruction" if estimates is not None else "camera",
        correct=sum(n for (label, chosen), n in counts.items() if label == chosen),
        total=total,
        confusion={f"{a}/{b}": n for (a, b), n in sorted(counts.items())},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument(
        "--camera-archive",
        type=Path,
        help="Append the live camera estimators using the original full-resolution exposures",
    )
    model_arguments(parser)
    args = parser.parse_args()
    with model_endpoint(args) as url:
        print(json.dumps(score(args, url), indent=2))
