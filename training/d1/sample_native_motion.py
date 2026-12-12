"""Freeze an independent sample of actual D1 decisions for compact-prompt distillation."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from build import view
from fit_pedal_step import DEV, PARENT, TRAIN

from drivers.local_vision.compact_d1 import action, prompt, unpack

SOURCES = {
    "train": TRAIN,
    "validation": {k: DEV[k] for k in (439031,)},
    "test": {k: DEV[k] for k in (481091, 367021)},
}


def select(path, seed, quota):
    receipt = json.loads(path.with_suffix(".result.json").read_text())
    if (
        seed == 61583
        or receipt["policyRevision"] != PARENT
        or receipt["seed"] != seed
        or receipt.get("branchedFrom")
        or receipt.get("initialAlternative")
        or receipt["startFrame"]
        or receipt["trafficDensity"] != "moderate"
    ):
        raise ValueError("Original unassisted independent D1 recording required")
    groups = defaultdict(list)
    with path.open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            d = row["decisionInterval"]
            if (
                row["observationFrame"] != i * 12
                or row["revision"] != PARENT
                or d["authority"] not in ("guard", "model")
                or any(row["operator"]["actualCommand"][k] != v for k, v in row["command"].items())
            ):
                raise ValueError("Incomplete D1 control history")
            if not d["modelCalled"]:
                continue
            name = action(row["modelInput"])
            if name:
                groups[name, d["maneuver"] == name].append((row["inputSHA256"], i))
    if receipt["controlTicks"] != i + 1:
        raise ValueError("Truncated recording")
    order = sorted(
        (rank, photo, k) for samples in groups.values() for rank, (photo, k) in enumerate(sorted(samples))
    )
    selected = set()
    for _, _, k in order:
        if all(abs(k - before) >= 5 for before in selected):
            selected.add(k)
            if len(selected) == quota:
                break
    return selected


def run(root, out):
    seen = set()
    for split, sources in SOURCES.items():
        for seed, source in sources.items():
            if seed in seen:
                raise ValueError("Traffic leakage")
            seen.add(seed)
            src = root / (source + ".jsonl")
            selected = select(src, seed, 72 if seed == 11003 else 24 if split == "train" else 56)
            d = out / split / str(seed)
            d.mkdir(parents=True, exist_ok=True)
            with (
                ZipFile(src.with_suffix(".inputs.zip")) as images,
                src.open() as f,
                (d / "decisions.jsonl").open("w") as records,
            ):
                for i, line in enumerate(f):
                    if i not in selected:
                        continue
                    r = json.loads(line)
                    s = r["modelInput"]
                    frame = r["observationFrame"]
                    im = f"{frame:07}.png"
                    photo = view(r, images.read(f"{frame:07}.jpg"))
                    (d / im).write_bytes(photo)
                    if unpack(json.loads(prompt(s))) != s:
                        raise ValueError("Irreversible observation")
                    y = r["answers"]["maneuver"]
                    q = {
                        "seed": seed,
                        "image": im,
                        "frame": frame,
                        "name": action(s),
                        "state": s,
                        "query": r["modelQuery"],
                        "choice": y["choice"],
                        "prior": y["probabilities"],
                        "pixels": r["modelViewSHA256"],
                        "photo": r["inputSHA256"],
                    }
                    records.write(json.dumps(q, allow_nan=False) + "\n")
            print(
                split,
                seed,
                len(selected),
                hashlib.sha256((d / "decisions.jsonl").read_bytes()).hexdigest()[:12],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
