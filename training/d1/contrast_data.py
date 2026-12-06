"""Extend the focused training set with matched restarts and nearby counterexamples."""

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from check_focus import check_files
from decision_dataset import clean, dump, rows, traffic
from focused_decisions import reviewed_fork, sample, split_for


def contrasts(root, directory, length):
    """Find opposite outcomes with the same menu and similar vehicle speeds."""
    ep = root / directory / "episodes"
    seed = int(directory.split("/")[0])
    refs = {r["frame"]: traffic(r) for r in rows(ep / "evaluator-traffic.jsonl")}
    outcomes = {r["sequence"]: r for r in rows(ep / "outcomes.jsonl")
                if r["window"] == "next_3s" and r["routeProgressM"] is not None and clean(r)}
    for event in rows(ep / "events.jsonl"):
        o = outcomes.get(event["sequence"])
        if not o or event["authority"] != "model" or event["feasible"] not in (
            ["yield", "creep"], ["yield", "proceed"], ["yield", "proceed", "creep"]
        ):
            continue
        progress = o["routeProgressM"]
        station = length - o["remainingMAtEnd"] - progress
        state = event["state"]
        if split_for(seed, station) != "train" or state["vehicle"]["gear"] != "D":
            continue
        frame = event["startFrame"]
        future = [refs[t] for t in range(frame, frame + 180, 12)]
        near = any(a["kind"] in ("pedestrian", "bicycle", "rider (bicycle or motorcycle)")
                   and abs(a["rightForwardM"][0]) < 3.5 and -1 <= a["rightForwardM"][1] <= 8
                   for a in state["nearbyRoadUsers"])
        speed = abs(state["vehicle"]["speedMph"])
        action = event["observedManeuver"]
        person = min(r.person for r in future[:6])
        gap = min(r.gap for r in future)
        if action == "yield" and speed < 7 and person < 2 and near:
            kind = "close_person_hold"
        elif action == "creep" and speed < 1.5 and progress > 3 and gap > 4 and not near:
            kind = "clear_departure"
        elif action == "proceed" and speed > 4 and progress > 7 and gap > 5 and near:
            kind = "nearby_clear_path"
        else:
            continue
        yield sample(seed, directory, frame, station, ep / event["image"], event["modelViewSHA256"],
                     state, event["query"], event["modelResponse"]["maneuver"], kind, action,
                     dict(caseSHA256=event["caseSHA256"], outcome=o, minPersonGapM=min(person, 99),
                          minGapM=min(gap, 99)))


def extend(source, root, experiments, review, dest):
    existing, _ = check_files(source)
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["schema"] != "westward.d1-focused.v2" or root.name != manifest["corpus"]:
        raise ValueError("Expected the V2 release and its matched corpus")
    if dest.exists():
        raise FileExistsError(dest)
    train = existing["train"]
    evidence = list(rows(source / "train/evidence.jsonl"))
    ledger = json.loads(review.read_text())
    new = [reviewed_fork(experiments / v["id"], v, root) for v in ledger["reviews"] if v.get("preferred")]
    pool = []
    for seed in manifest["splits"]["train"]["seeds"]:
        report = json.loads((root / str(seed) / "sections.json").read_text())
        for seg in report["segments"]:
            pool.extend(contrasts(root, seg["directory"], report["routeLengthM"]))
    # Prefer ambiguous retention decisions. Keep at most one per encounter and choice set.
    pool.sort(key=lambda item: max(item[0]["teacherDistribution"].values()))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        stage = Path(scratch) / "data"
        shutil.copytree(source, stage)
        for r, e, path in new + pool:
            if split_for(e["seed"], e["stationM"]) != "train":
                raise ValueError("An additional example is outside the training partition")
            if "trials" not in e and any(
                old["seed"] == e["seed"] and abs(old["stationM"] - e["stationM"]) < 35
                and prior["state"]["feasiblePaths"].keys() == r["state"]["feasiblePaths"].keys()
                for prior, old in zip(train, evidence, strict=True)
            ):
                continue
            train.append(r)
            evidence.append(e)
            shutil.copyfile(path, stage / "train" / r["image"])
        for row in train:
            row["sampleWeight"] = 1.0
        meta = manifest["splits"]["train"]
        for name, records in (("rows", train), ("evidence", evidence)):
            file = stage / "train" / f"{name}.jsonl"
            file.write_text("".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in records))
            meta[name + "SHA256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        changes = Counter(r["label"] for r in train if r["teacher"] != r["label"])
        meta.update(rows=len(train), labels=Counter(r["label"] for r in train),
                    corrected=sum(changes.values()), corrections=changes,
                    scenarios=Counter(e["scenario"] for e in evidence))
        manifest.pop("lossBalance")
        manifest.update(schema="westward.d1-contrast.v3", sourceTrainSHA256=hashlib.sha256(
            (source / "train/rows.jsonl").read_bytes()).hexdigest())
        dump(stage / "manifest.json", manifest)
        dump(stage / "additional-review.json", ledger)
        shutil.copyfile(Path(__file__).with_name("CONTRAST_DATASET.md"), stage / "README.md")
        check_files(stage)
        stage.rename(dest)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "root", "experiments", "review", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    extend(args.source, args.root, args.experiments, args.review, args.dest)
