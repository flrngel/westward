"""Bind measured driving choices to the original D1 road prompt and exact RGB montage."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from fresh_preferences import SPLITS, target_for
from PIL import Image

from drivers.local_vision.brake_observation import describe_lamps

ARCHIVED = {8421: "train", 17389: "validation", 29443: "test"}
FIELDS = ("seed", "section", "frame", "state", "query", "menu", "image", "pixels")


def road_input(row):
    r = json.loads(json.dumps({k: row[k] for k in FIELDS}))
    temp = {"maneuver": {"instructions": ""}}
    describe_lamps(r["state"], temp)
    suffix = temp["maneuver"]["instructions"]
    if suffix:
        query = r["query"]["maneuver"]
        if not query["instructions"].endswith(suffix):
            raise ValueError("Unrecognized lamp instruction")
        query["instructions"] = query["instructions"][: -len(suffix)]
    for actor in r["state"]["nearbyRoadUsers"]:
        actor.pop("rearLampObservation", None)
    return r


def build(fresh, banks, trials, media, output):
    groups = {k: [] for k in ("train", "validation", "test")}
    seen = set()

    def add(row, target, split, origin):
        if ({**SPLITS, **ARCHIVED}).get(row["seed"]) != split:
            raise ValueError("Unknown traffic seed or wrong split")
        key = (row["seed"], row["section"], row["frame"])
        if key in seen:
            raise ValueError("Duplicate choice")
        seen.add(key)
        r = road_input(row)
        r["image"] = str(Path(origin) / r["image"])
        with Image.open(media / r["image"]) as image:
            if (
                hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
                != r["pixels"]
            ):
                raise ValueError("Training image changed")
        groups[split].append({"input": r, "target": target})

    for split in groups:
        with (fresh / f"{split}.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                add(r["input"], r["target"], split, "fresh")
    by = {}
    for bank in banks:
        for seed in ARCHIVED:
            with (bank / f"inputs-{seed}.jsonl").open() as f:
                for line in f:
                    r = road_input(json.loads(line))
                    k = seed, r["section"], r["frame"]
                    if k in by and any(
                        by[k][name] != r[name]
                        for name in ("pixels", "state", "query", "menu")
                    ):
                        raise ValueError("Conflicting archived D1 input")
                    by[k] = r
    for f in sorted(trials.glob("[0-9]*.json")):
        m = json.loads(f.read_text())
        j = m["job"]
        r = by[j["seed"], j["section"], j["frame"]]
        if r["pixels"] != m["modelViewSHA256"] or r["menu"] != ["yield", j["action"]]:
            raise ValueError("Physical trial does not match the observed action")
        y = target_for(j["action"], (m["keep"], m["shift"]), m["follow"])
        if y:
            add(r, y, ARCHIVED[j["seed"]], "archive")
    output.mkdir(parents=True, exist_ok=True)
    stats = {}
    for k, rows in groups.items():
        with (output / f"{k}.jsonl").open("w") as f:
            for item in rows:
                f.write(json.dumps(item, separators=(",", ":")) + "\n")
        stats[k] = {
            "samples": len(rows),
            "seeds": dict(Counter(r["input"]["seed"] for r in rows)),
            "safety": sum(
                r["target"]["reason"]
                in ("incident", "clearance", "continuation incident")
                for r in rows
            ),
        }
    (output / "counts.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fresh", "trials", "media", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("banks", nargs="+", type=Path)
    a = p.parse_args()
    print(build(a.fresh, a.banks, a.trials, a.media, a.output))
