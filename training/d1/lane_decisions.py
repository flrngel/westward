"""Collect low-speed adjacent-traffic decisions without labeling an untried maneuver."""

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

MENU = ["yield", "proceed"]


def observations(root, directory, length, seed):
    ep = root / directory / "episodes"
    outcomes = {o["sequence"]: o for o in rows(ep / "outcomes.jsonl")
                if o["window"] == "next_3s" and o["routeProgressM"] is not None and clean(o)}
    refs = {r["frame"]: traffic(r) for r in rows(ep / "evaluator-traffic.jsonl")}
    for e in rows(ep / "events.jsonl"):
        o = outcomes.get(e["sequence"])
        if not o or e["authority"] != "model" or e["feasible"] != MENU:
            continue
        s = e["state"]
        if s["vehicle"]["gear"] != "D" or not 0 <= s["vehicle"]["speedMph"] < 10:
            continue
        t, action = e["startFrame"], e["observedManeuver"]
        progress = o["routeProgressM"]
        station = length - o["remainingMAtEnd"] - progress
        horizon = [refs[f] for f in range(t, t + 180, 12)]
        gap = min(v.gap for v in horizon)
        person = min(v.person for v in horizon)
        road, actors = s["road"], s["nearbyRoadUsers"]
        front = s["temporal"]["frontGapM"]
        if action == "yield" and ((front is not None and front <= 6 and gap <= 6) or
                                  (person < 2 and any(abs(a["rightForwardM"][0]) < 3 and
                                   0 <= a["rightForwardM"][1] < 8 for a in actors))):
            kind = "near_obstacle_hold"
        elif (action == "proceed" and progress >= 7 and o["slowSeconds"] <= 0.4
              and gap > 8 and person > 12 and (front is None or front > 18)
              and not any(v.stop or v.line < 35 and v.phase in ("red", "amber") for v in horizon)
              and not road["visibleCrosswalk"] and not road["occludedSides"] and not road["constraint"]
              and not road["clearingIntersection"] and road["plannedStopLineAheadM"] is None
              and road["signalForOurApproach"] not in ("amber", "red")
              and (road["stopLineAheadM"] is None or road["stopLineAheadM"] >= 45)
              and any(a["relation"].startswith("alongside") and a["kind"] in ("car", "truck", "bus", "van")
                      and abs(a["rightForwardM"][0]) < 5 for a in actors)
              and not any("proceed" in a["conflictsWith"] for a in actors)
              and len(road["forwardStripSurface"]) >= 2
              and all(b["livePavementFraction"] >= .93 for b in road["forwardStripSurface"][:2])):
            kind = "adjacent_traffic_release"
        else:
            continue
        answer = e["modelResponse"]["maneuver"]
        if answer["choice"] != action:
            raise ValueError("Executed maneuver differs from D1")
        yield sample(seed, directory, t, station, ep / e["image"], e["modelViewSHA256"], s, e["query"],
                     answer, kind, action, dict(caseSHA256=e["caseSHA256"], outcome=o,
                                                minGapM=min(gap, 99), minPersonGapM=min(person, 99)))


def build(source, corpus, forks, review, output):
    original, _ = check_files(source)
    manifest = json.loads((source / "manifest.json").read_text())
    if output.exists() or manifest["schema"] != "westward.d1-contrast.v3" or manifest["corpus"] != corpus.name:
        raise ValueError("Expected V3, the corresponding route corpus and a fresh destination")
    pool = []
    for seed in (8421, 17389, 29443):
        report = json.loads((corpus / str(seed) / "sections.json").read_text())
        for segment in report["segments"]:
            pool.extend(observations(corpus, segment["directory"], report["routeLengthM"], seed))
    # Preserve scarce holds first. Rank releases by the original, unadapted D1 uncertainty.
    pool.sort(key=lambda x: (x[0]["label"] != "yield", max(x[0]["teacherDistribution"].values())))
    pairs = [reviewed_fork(forks / v["id"], v, corpus) for v in json.loads(review.read_text()) if v["preferred"]]
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        shutil.copytree(source, stage)
        for split, items in original.items():
            folder = stage / split
            evidence = list(rows(folder / "evidence.jsonl"))
            meta = manifest["splits"][split]
            meta["originalRows"] = len(items)
            extra = Counter()
            for row, ev, image in pairs + pool:
                if split_for(ev["seed"], ev["stationM"]) != split:
                    continue
                if any(old["seed"] == ev["seed"] and abs(old["stationM"] - ev["stationM"]) < 35
                       and list(r["query"]["maneuver"]["criteria"]) == MENU
                       for r, old in zip(items, evidence, strict=True)):
                    continue
                if extra[ev["scenario"]] >= (24 if split == "train" else 12):
                    continue
                items.append(dict(row, sampleWeight=1.0))
                evidence.append(ev)
                shutil.copyfile(image, folder / row["image"])
                extra[ev["scenario"]] += 1
            for name, records in (("rows", items), ("evidence", evidence)):
                path = folder / f"{name}.jsonl"
                path.write_text("".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in records))
                meta[name + "SHA256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            changes = Counter(r["label"] for r in items if r["teacher"] != r["label"])
            meta.update(rows=len(items), additions=extra, corrected=sum(changes.values()), corrections=changes,
                        labels=Counter(r["label"] for r in items), scenarios=Counter(e["scenario"] for e in evidence))
            print(split, len(items), extra)
        manifest.update(schema="westward.d1-lane.v5")
        dump(stage / "manifest.json", manifest)
        shutil.copyfile(review, stage / "lane-review.json")
        shutil.copyfile(Path(__file__).with_name("LANE_DECISIONS.md"), stage / "README.md")
        check_files(stage)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "corpus", "forks", "review", "output"):
        parser.add_argument(key, type=Path)
    build(**vars(parser.parse_args()))
