"""Extend the lane decision split using demonstrated departures behind moving traffic."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from check_focus import check_files
from decision_dataset import clean, dump, rows, traffic
from focused_decisions import sample, split_for


def examples(root):
    for seed in (8421, 17389, 29443):
        m = json.loads((root / str(seed) / "sections.json").read_text())
        for segment in m["segments"]:
            folder = root / segment["directory"] / "episodes"
            outcomes = {
                o["sequence"]: o
                for o in rows(folder / "outcomes.jsonl")
                if o["window"] == "next_3s" and clean(o) and o["routeProgressM"] is not None
            }
            refs = {r["frame"]: traffic(r) for r in rows(folder / "evaluator-traffic.jsonl")}
            for e in rows(folder / "events.jsonl"):
                if (
                    e["authority"] != "model"
                    or e["sequence"] not in outcomes
                    or e["feasible"] != ["yield", "proceed"]
                ):
                    continue
                s = e["state"]
                front = s["temporal"]["frontGapM"]
                a = e["observedManeuver"]
                v = s["vehicle"]["speedMph"]
                rate = s["temporal"]["closingMps"]
                o = outcomes[e["sequence"]]
                dist = o["routeProgressM"]
                t = e["startFrame"]
                st = m["routeLengthM"] - o["remainingMAtEnd"] - dist
                split = split_for(seed, st)
                if split is None or front is None or front > 18 or not 0 <= v <= 20 or rate is None:
                    continue
                future = [refs[f] for f in range(t, t + 180, 12)]
                road = s["road"]
                lead = future[0].lead
                if (
                    abs(front - lead) > max(2.0, 0.3 * front)
                    or road["occludedSides"]
                    or road["plannedStopLineAheadM"] is not None
                ):
                    continue
                if road["signalForOurApproach"] in ("amber", "red") or any(
                    v.stop or (v.line < 22 and v.phase in ("amber", "red")) or v.person < 10 for v in future
                ):
                    continue
                if (
                    a == "proceed"
                    and front > 3.5
                    and min(v.gap for v in future) > 2.25
                    and dist > max(4, v * 0.447 * 2.5)
                    and v * 0.447 - rate > 1.0
                    and o["slowSeconds"] <= 0.8
                ):
                    yield split, seed, st, folder, e, o, lead, min(v.gap for v in future)


def extend(source, corpus, output):
    original, _ = check_files(source)
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["schema"] != "westward.d1-lane.v5" or corpus.name != manifest["corpus"]:
        raise ValueError("Expected V5 and the same historical episodes")
    pool = list(examples(corpus))
    # Start with the hardest successful choices. Never infer a label from
    # the untried alternative. The existing holds remain in every split.
    pool.sort(key=lambda item: item[4]["modelResponse"]["maneuver"]["probabilities"]["proceed"])
    shutil.copytree(source, output, ignore=shutil.ignore_patterns("features"))
    seen = {r["pixels"] for group in original.values() for r in group}
    for split, items in original.items():
        target = output / split
        evidence = list(rows(target / "evidence.jsonl"))
        meta = manifest["splits"][split]
        added = []
        for part, seed, station, folder, event, outcome, lead, gap in pool:
            if part != split or event["modelViewSHA256"] in seen:
                continue
            if any(a == seed and abs(station - b) < 35 for a, b in added):
                continue
            if any(ev["seed"] == seed and abs(ev["stationM"] - station) < 6 for ev in evidence):
                continue
            frame = event["startFrame"]
            row, proof, image = sample(
                seed,
                str(folder.parent.relative_to(corpus)),
                frame,
                station,
                folder / event["image"],
                event["modelViewSHA256"],
                event["state"],
                event["query"],
                event["modelResponse"]["maneuver"],
                "moving_lead_departure",
                "proceed",
                {"caseSHA256": event["caseSHA256"], "outcome": outcome, "leadM": lead, "minGapM": gap},
            )
            if row["teacher"] != "proceed":
                raise ValueError("Departure was not executed by D1")
            items.append(dict(row, sampleWeight=1.0))
            evidence.append(proof)
            added.append((seed, station))
            seen.add(row["pixels"])
            shutil.copyfile(image, target / row["image"])
        for name, data in (("rows", items), ("evidence", evidence)):
            file = target / (name + ".jsonl")
            file.write_text("".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in data))
            meta[name + "SHA256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        meta["rows"] = len(items)
        meta["additions"]["moving_lead_departure"] = len(added)
        meta["labels"] = Counter(r["label"] for r in items)
        meta["scenarios"] = Counter(r["scenario"] for r in evidence)
        print(split, len(items), len(added))
    manifest["schema"] = "westward.d1-flow.v6"
    dump(output / "manifest.json", manifest)
    check_files(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "corpus", "output"):
        parser.add_argument(key, type=Path)
    extend(**vars(parser.parse_args()))
