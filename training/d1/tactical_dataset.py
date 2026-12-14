"""Append paired, multi-second decisions without fitting on the final commute seed."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from check_focus import check_files
from decision_dataset import clean, dump, rows
from focused_decisions import sample, split_for
from PIL import Image


def choice(pair):
    # Score only executed actions with the same physical start. Keep a slower
    # maneuver when that is the only outcome with a clean, well-spaced finish.
    trials = pair["trials"]
    if len(trials) != 2 or any(not q["outcome"]["complete"] for q in trials):
        return
    ok = []
    for q in trials:
        good = clean(q["outcome"])
        person = min(s["clearance"]["person"]["gapM"] for s in q["steps"])
        body = min(s["clearance"]["vehicle"]["gapM"] for s in q["steps"])
        ok.append(good and person > 1.1 and body > 0.45)
    if ok == [False, False]:
        return
    d = [q["outcome"]["routeProgressM"] for q in trials]
    best = ok.index(True) if ok[0] != ok[1] else int(d[1] > d[0])
    if ok[0] == ok[1] and abs(d[1] - d[0]) < max(2.0, 0.06 * max(d)):
        return
    return trials[best]["action"]


def build(source, forks, out):
    original, _ = check_files(source)
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["schema"] = "westward.d1-tactical.v8"
    seen = {r["pixels"] for group in original.values() for r in group}
    shutil.copytree(source, out, ignore=shutil.ignore_patterns("features"))
    counts = {}
    for split, items in original.items():
        folder = out / split
        ev = list(rows(folder / "evidence.jsonl"))
        meta = manifest["splits"][split]
        adds = Counter()
        for f in sorted(forks.glob("*/comparison.json")):
            p = json.loads(f.read_text())
            decision = p["decision"]
            pixels = decision["modelViewSHA256"]
            if p["seed"] not in (8421, 17389, 29443) or p["split"] != split_for(
                p["seed"], p["stationM"]
            ):
                raise ValueError("Contaminated split")
            label = choice(p)
            if p["split"] != split or not label or pixels in seen:
                continue
            row, proof, img = sample(
                p["seed"],
                p["job"]["episode"],
                p["frame"],
                p["stationM"],
                f.parent / "input.png",
                pixels,
                decision["modelInput"],
                decision["modelQuery"],
                decision["answers"]["maneuver"],
                "paired_" + p["job"]["kind"],
                label,
                {
                    "pairSHA256": hashlib.sha256(f.read_bytes()).hexdigest(),
                    "seconds": len(p["trials"][0]["steps"]) * 0.2,
                    "trials": [
                        {"action": q["action"], "outcome": q["outcome"]}
                        for q in p["trials"]
                    ],
                },
            )
            with Image.open(img) as image:
                if hashlib.sha256(image.convert("RGB").tobytes()).hexdigest() != pixels:
                    raise ValueError("Paired image mismatch")
            if (
                max(row["targetDistribution"], key=row["targetDistribution"].get)
                != label
            ):
                continue
            seen.add(pixels)
            items.append(dict(row, sampleWeight=1.0))
            ev.append(proof)
            shutil.copyfile(img, folder / row["image"])
            adds[proof["scenario"], row["teacher"] != label] += 1
        for name, items2 in [("rows", items), ("evidence", ev)]:
            path = folder / f"{name}.jsonl"
            path.write_text(
                "".join(
                    json.dumps(x, separators=(",", ":"), allow_nan=False) + "\n"
                    for x in items2
                )
            )
            meta[name + "SHA256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        meta.update(
            rows=len(items),
            weightSum=sum(r["sampleWeight"] for r in items),
            labels=dict(Counter(r["label"] for r in items)),
            scenarios=dict(Counter(e["scenario"] for e in ev)),
        )
        corrections = Counter(r["label"] for r in items if r["teacher"] != r["label"])
        meta.update(corrected=sum(corrections.values()), corrections=dict(corrections))
        counts[split] = {str(k): v for k, v in adds.items()}
    manifest["tacticalPairs"] = counts
    dump(out / "manifest.json", manifest)
    check_files(out)
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "forks", "out"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
