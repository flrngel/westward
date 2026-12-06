"""Materialize the camera-reviewed training subset without changing the frozen evaluation sets."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from decision_dataset import dump, rows, training_weights


def materialize(source, review_file, destination):
    if destination.exists():
        raise FileExistsError(destination)
    ledger = json.loads(review_file.read_text())
    manifest = json.loads((source / "manifest.json").read_text())
    judgments = {case["case"]: case for case in ledger["trainingCorrections"]}
    if len(judgments) != len(ledger["trainingCorrections"]):
        raise ValueError("Duplicate review entry")
    if manifest["splits"]["train"]["rowsSHA256"] != ledger["originalTrainSHA256"]:
        raise ValueError("Review belongs to another training set")
    manifest.update(schema="westward.d1-reviewed-supervision.v1", review=review_file.name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for split, info in manifest["splits"].items():
            src, dest = source / split, stage / split
            if hashlib.sha256((src / "rows.jsonl").read_bytes()).hexdigest() != info["rowsSHA256"]:
                raise ValueError(f"Wrong {split} inputs")
            if split != "train":
                shutil.copytree(src, dest)
                continue
            (dest / "images").mkdir(parents=True)
            selected, seen = [], set()
            pairs = zip(rows(src / "rows.jsonl"), rows(src / "evidence.jsonl"), strict=True)
            for index, (row, ev) in enumerate(pairs):
                if (row["pixels"], row["teacher"], row["label"]) != (ev["pixels"], ev["teacher"], ev["label"]):
                    raise ValueError("Mismatched decision and evidence")
                if row["label"] != row["teacher"]:
                    case = judgments[ev["case"]]
                    if (case["originalRow"], case["base"], case["target"]) != (index, row["teacher"], row["label"]):
                        raise ValueError("Review does not match the available choices")
                    seen.add(ev["case"])
                    if case["decision"] == "exclude":
                        continue
                    pair = case.get("comparison", {})
                    if (case["decision"] != "retain" or pair.get("caseSHA256") != ev["case"]
                            or pair["startFrame"] != ev["frame"]
                            or [trial["action"] for trial in pair["trials"]] != [row["teacher"], row["label"]]):
                        raise ValueError("A retained correction needs measured branch evidence")
                    ev["review"] = case
                    ev["pairedExperiment"] = pair["path"]
                    ev["source"] = row["source"] = "paired_outcome"
                selected.append((row, ev))
            if seen != judgments.keys():
                raise ValueError("Incomplete training correction audit")
            weights = training_weights([ev for _, ev in selected])
            counts, scenes, sources, corrected = Counter(), Counter(), Counter(), Counter()
            with (dest / "rows.jsonl").open("w") as out, (dest / "evidence.jsonl").open("w") as evidence:
                for row, ev in selected:
                    row["sampleWeight"] = weights[ev["case"]]
                    img = Path(row["image"])
                    try:
                        os.link(src / img, dest / img)
                    except OSError:
                        shutil.copyfile(src / img, dest / img)
                    out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                    evidence.write(json.dumps(ev, separators=(",", ":"), allow_nan=False) + "\n")
                    counts[row["label"]] += 1
                    scenes[ev["scenario"]] += 1
                    sources[row["source"]] += 1
                    if row["teacher"] != row["label"]:
                        corrected[ev["scenario"]] += 1
            info.update(rows=len(selected), labels=counts, scenarios=scenes, sources=sources,
                        corrected=corrected.total(), correctionsByScenario=corrected,
                        rowsSHA256=hashlib.sha256((dest / "rows.jsonl").read_bytes()).hexdigest())
        dump(stage / "manifest.json", manifest)
        shutil.copyfile(review_file, stage / review_file.name)
        info = manifest["splits"]["train"]
        (stage / "README.md").write_text(
            "# Reviewed D1 driving decisions\n\n"
            f"The training split contains {info['rows']} decisions, including {info['corrected']} "
            "changes to the original D1 choice supported by three-second same-state comparisons. "
            "The remaining training rows agree with D1 and carry weak supervision. "
            "The original validation and test splits are frozen and include heuristic labels.\n\n"
            "Each split contains rows.jsonl, one camera and reconstruction PNG per decision, and "
            "offline evidence.jsonl. Only the PNG, state and query are policy inputs. Read the "
            "bundled review ledger for each proposed correction, including the exclusions. "
            "Long-distance driving improvement has yet to be demonstrated.\n")
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    materialize(args.source, args.review, args.destination)
