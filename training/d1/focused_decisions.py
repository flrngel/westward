"""Build D1 supervision from measured action forks and hard, successful safety decisions."""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from decision_dataset import clean, dump, rows, traffic

# Keep all repeated approaches, including alternate episodes, in a single development partition.
VALIDATION_ROADS = ((3000, 4000), (7600, 8300), (9540, 9850), (12200, 12400))
TEST_SEED = 29443


def split_for(seed, station):
    if seed == TEST_SEED:
        return "test"
    for low, high in VALIDATION_ROADS:
        if low <= station < high:
            return "validation"
        if low-35 <= station < high+35:
            return None
    return "train"


def sample(seed, episode, frame, station, image, pixels, state, query, answer, category, label, evidence):
    choices = set(query["maneuver"]["criteria"])
    dist = answer["probabilities"]
    if (len(choices) < 2 or choices != set(dist) or choices != set(state["feasiblePaths"])
            or answer["choice"] != max(dist, key=dist.get) or label not in choices
            or not math.isclose(sum(dist.values()), 1, abs_tol=1e-5)):
        raise ValueError("Invalid native D1 choice or distribution")
    key = hashlib.sha256(f"{episode}/{frame}/{pixels}".encode()).hexdigest()
    changed = answer["choice"] != label
    # A fork only compared two actions. Do not suppress a third option that was never driven.
    if changed:
        target = dict(dist)
        transfer = 0.8 * target[answer["choice"]]
        target[answer["choice"]] -= transfer
        target[label] += transfer
    else:
        target = {k: 0.4 * v + 0.6 * (k == label) for k, v in dist.items()}
    row = dict(frame=frame, image=f"images/{key}.png", pixels=pixels, state=state, query=query,
               teacher=answer["choice"], teacherDistribution=dist, label=label, targetDistribution=target,
               source="paired_outcome" if changed else "observed_safety_decision")
    proof = dict(case=key, seed=seed, episode=episode, frame=frame, stationM=round(station, 2),
                 scenario=category, base=answer["choice"], label=label, **evidence)
    return row, proof, image


def stop_and_release(events, refs, outcomes, length):
    """Link red braking and a green departure to the same physical bar on the same traversal."""
    stopped = []
    for e in events:
        f = e["startFrame"]
        o = outcomes[e["sequence"]]
        state = e["state"]
        road = state["road"]
        ref = refs[f]
        phase = road["signalForOurApproach"]
        speed = abs(state["vehicle"]["speedMph"])
        if (ref.phase != phase or phase not in ("red", "green") or road["clearingIntersection"]
                or not 1.8 <= ref.line <= 24 or road["stopLineAheadM"] is None
                or abs(ref.line - road["stopLineAheadM"]) > 4 or ref.person < 8):
            continue
        station = length - o["remainingMAtEnd"] - o["routeProgressM"]
        line = station + ref.line
        action = e["observedManeuver"]
        if (phase == "red" and action == "approach_stop" and speed >= 3 and ref.line >= 6
                and 0.75 < o["routeProgressM"] < ref.line - 2.3 and o["slowSeconds"] >= 0.4):
            stopped.append((line, e))
        if phase != "green" or action != "proceed" or speed > 3 or o["routeProgressM"] < 4 or ref.gap < 6:
            continue
        for bar, approach in reversed(stopped):
            start = approach["startFrame"]
            if f-start > 60*90:
                break
            if abs(bar-line) > 2 or f-start < 180:
                continue
            if not any(refs[t].phase == "red" and 2.2 < refs[t].line < 6
                       for t in range(start, f, 12)):
                continue
            if any(refs[t].phase == "red" and refs[t].line < 10 for t in range(f, f+120, 12)):
                continue
            proof = dict(stopFrame=start, releaseFrame=f, referenceBarM=round(bar, 2),
                         releaseBarM=round(line, 2))
            yield approach, "red_approach", proof
            yield e, "green_release", proof
            stopped = []
            break


def anchors(episode, root, length):
    refs, riders = {}, {}
    for record in rows(episode / "evaluator-traffic.jsonl"):
        frame = record["frame"]
        refs[frame] = traffic(record)
        riders[frame] = {a["actorId"]: a["center"] for a in record["actors"] if a["kind"] == "bike"}
    outcomes = {o["sequence"]: o for o in rows(episode / "outcomes.jsonl")
                if o["window"] == "next_3s" and clean(o) and o["routeProgressM"] is not None}
    events = [e for e in rows(episode / "events.jsonl") if e["authority"] == "model"
              and e["sequence"] in outcomes and e["state"]["vehicle"]["gear"] == "D"]
    speeds = {e["startFrame"]: abs(e["state"]["vehicle"]["speedMph"]) for e in events}
    name = str(episode.parent.relative_to(root))
    seed = int(name.split("/")[0])

    def make(e, category, **data):
        f = e["startFrame"]
        o = outcomes[e["sequence"]]
        station = length - o["remainingMAtEnd"] - o["routeProgressM"]
        return sample(seed, name, f, station, episode/e["image"], e["modelViewSHA256"], e["state"],
                      e["query"], e["modelResponse"]["maneuver"], category, e["observedManeuver"],
                      dict(caseSHA256=e["caseSHA256"], outcome=o, **data))

    for e, kind, pair in stop_and_release(events, refs, outcomes, length):
        yield make(e, kind, signalPair=pair)

    for e in events:
        f = e["startFrame"]
        o = outcomes[e["sequence"]]
        chosen = e["observedManeuver"]
        state = e["state"]
        road = state["road"]
        ref = refs[f]
        h = [refs[t] for t in range(f, f+180, 12)]
        speed = abs(state["vehicle"]["speedMph"])
        gap = state["temporal"]["frontGapM"]
        progress = o["routeProgressM"]
        near = min(x.person for x in h[:5])
        seen = any(a["kind"] in ("pedestrian", "bicycle", "rider (bicycle or motorcycle)")
                   and abs(a["rightForwardM"][0]) < 5 and -2 <= a["rightForwardM"][1] < 14
                   for a in state["nearbyRoadUsers"])
        kind = None
        if (chosen == "yield" and set(e["feasible"]) == {"yield", "creep"}
                and speed < 3 and progress >= 1 and ref.person <= 0.5
                and any(a["kind"] == "bicycle" and a["relation"].startswith("blocking front")
                        for a in state["nearbyRoadUsers"])):
            # A rider alongside can clear the car within the three-second outcome window.
            # Require an observed pause and the same rider moving ahead during the window.
            for actor, (x, z) in riders[f].items():
                end = riders[f+168].get(actor)
                if abs(x) > 2 or not -1 <= z <= 2 or end is None or end[1] < 6:
                    continue
                pause = min(speeds.get(t, math.inf) for t in range(f, f+48, 12))
                if pause <= 0.25:
                    yield make(e, "passing_rider_wait", riderStartM=[x, z], riderEndM=end,
                               endFrame=f+168, minimumInitialSpeedMph=pause)
                    break
        if chosen == "yield" and speed < 3 and progress < 1:
            if near <= 3 and (seen or road["visibleCrosswalk"]):
                kind = "person_wait"
            elif (ref.phase == road["signalForOurApproach"] == "red" and 2.2 < ref.line < 7
                  and not road["clearingIntersection"] and all(x.phase == "red" for x in h[:5])):
                kind = "red_wait"
            elif ref.lead < 5 and gap is not None and gap < 7 and all(x.lead < 6 for x in h[:5]):
                kind = "queue_wait"
        elif (chosen == "approach_crosswalk" and seen and 4 < ref.person < 20
              and 0.75 < progress < ref.person - 1 and min(x.person for x in h) > 1):
            kind = "crosswalk_approach"
        elif (chosen == "approach_junction" and 1 < progress and min(x.gap for x in h) > 3
              and progress <= state["feasiblePaths"][chosen]["inThreeSecondsM"][1] + 0.2):
            kind = "junction_approach"
        elif (chosen == "slow_for_traffic" and gap is not None and abs(gap-ref.lead) < 4
              and 5 < ref.lead < 22 and progress > 2 and min(x.gap for x in h) > 2.5
              and speed >= 5 and state["temporal"]["closingMps"] is not None
              and state["temporal"]["closingMps"] > 0.5):
            kind = "closing_lead"
        if kind:
            yield make(e, kind, minPersonGapM=min(99, round(near, 3)), minGapM=min(99, round(min(x.gap for x in h), 3)),
                       phase=ref.phase, lineM=min(999, round(ref.line, 2)))


def existing_pairs(root):
    for run in sorted(root.glob("[0-9]*/sections/from-*/matched/creep-at-*.pair.json")):
        pair = json.loads(run.read_text())
        a, b = pair["trials"]
        if ([a["action"], b["action"]] != ["yield", "creep"] or not all(clean(t["outcome"]) for t in (a, b))
                or -pair["firstMinusSecondRouteProgressM"] < 0.5):
            continue
        directory = run.parent.parent
        episode = directory / "episodes"
        frame = pair["startFrame"]
        seed = int(directory.parents[1].name)
        e = next(r for r in rows(episode / "events.jsonl") if r["startFrame"] == frame)
        if e["caseSHA256"] != pair["caseSHA256"]:
            raise ValueError("Mismatched archived experiment")
        length = json.loads((root/str(seed)/"sections.json").read_text())["routeLengthM"]
        station = length - a["outcome"]["remainingMAtEnd"] - a["outcome"]["routeProgressM"]
        yield sample(seed, str(directory.relative_to(root)), frame, station, episode/e["image"],
                     e["modelViewSHA256"], e["state"], e["query"], e["modelResponse"]["maneuver"],
                     "cautious_restart", "creep", dict(trials=pair["trials"], caseSHA256=e["caseSHA256"],
                     experiment=str(run.relative_to(root)), method="full_history"))


def reviewed_fork(folder, verdict, root):
    raw = (folder / "comparison.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != verdict["comparisonSHA256"]:
        raise ValueError("The measured comparison changed after review")
    data = json.loads(raw)
    first, second = data["trials"]
    preferred = verdict["preferred"]
    by_action = {branch["action"]: branch for branch in (first, second)}
    selected = by_action[preferred]
    decision = data["decision"]
    answer = decision["answers"]["maneuver"]
    source = root/data["job"]["episode"]/"episodes/events.jsonl"
    original = next(e for e in rows(source) if e["startFrame"] == data["frame"])
    if (original["observedManeuver"] != answer["choice"] or original["query"] != decision["modelQuery"]
            or original["state"]["feasiblePaths"] != decision["modelInput"]["feasiblePaths"]):
        raise ValueError("The warm start changed the original question, paths or selected maneuver")
    if (first["action"] != answer["choice"] or len(by_action) != 2
            or data["job"] != verdict["job"] or not all(clean(b["outcome"]) for b in by_action.values())
            or any(len(t["steps"]) != 15 for t in (first, second))):
        raise ValueError("Inconsistent reviewed trials")
    other = second if selected is first else first
    delta = selected["outcome"]["routeProgressM"] - other["outcome"]["routeProgressM"]
    if preferred == "yield":
        # Check body separation on the same side of the decision in both trials.
        def clearance(t):
            return min(step["clearance"]["person"]["gapM"] for step in t["steps"])
        if clearance(other) > 0.6 or clearance(selected)-clearance(other) < 0.15:
            raise ValueError("No measured vulnerable-user clearance benefit")
    else:
        if delta < 0.5 or min(step["gapM"] for step in selected["steps"]) < 3:
            raise ValueError("Insufficient forward benefit or available space")
        if any("clearance" in step and step["clearance"]["person"]["gapM"] < 0.75
               for step in selected["steps"]):
            raise ValueError("Close pass in a proposed release")
    seed = data["seed"]
    length = json.loads((root/str(seed)/"sections.json").read_text())["routeLengthM"]
    proof = {k: data[k] for k in ("prefixSHA256", "startSHA256", "recordedInputMatch", "trials")}
    proof.update(method="matched_camera_warm_start", experiment=folder.name, rationale=verdict["reason"],
                 originalCase=original["caseSHA256"], originalChoiceAndPathsMatch=True)
    return sample(seed, data["job"]["episode"], data["frame"], length-data["remainingM"],
                  folder/"input.png", decision["modelViewSHA256"], decision["modelInput"], decision["modelQuery"],
                  answer, verdict["scenario"], preferred, proof)


def choose(pool):
    # Retain a hard example from each encounter. Paired red and green decisions travel together.
    selected, seen = [], set()
    positions = defaultdict(list)
    cap = Counter()
    for row, evidence, image in sorted(pool, key=lambda item: (
            "trials" not in item[1], item[1].get("signalPair", {}).get("stopFrame", 0),
            item[0]["teacherDistribution"][item[0]["teacher"]], item[1]["case"])):
        station, scenario = evidence["stationM"], evidence["scenario"]
        key = (evidence["seed"], scenario)
        if row["pixels"] in seen or any(abs(station-m) < 35 for m in positions[key]):
            continue
        if "trials" not in evidence and cap[scenario] >= 5:
            continue
        seen.add(row["pixels"])
        positions[key].append(station)
        cap[scenario] += 1
        selected.append((row, evidence, image))
    pairs = Counter((e["episode"], e["signalPair"]["stopFrame"]) for _, e, _ in selected if "signalPair" in e)
    return [(r, e, p) for r, e, p in selected if "signalPair" not in e
            or pairs[e["episode"], e["signalPair"]["stopFrame"]] == 2]


def export(root, experiments, review, destination):
    from check_focus import balance_training

    if destination.exists():
        raise FileExistsError(destination)
    pool = list(existing_pairs(root))
    for run in json.loads((root / "corpus.json").read_text())["runs"]:
        report = json.loads((root / str(run["seed"]) / "sections.json").read_text())
        for section in report["segments"]:
            pool.extend(anchors(root/section["directory"]/"episodes", root, report["routeLengthM"]))
    for verdict in json.loads(review.read_text())["reviews"]:
        if verdict.get("preferred"):
            pool.append(reviewed_fork(experiments / verdict["id"], verdict, root))
    groups = defaultdict(list)
    for entry in pool:
        e = entry[1]
        split = split_for(e["seed"], e["stationM"])
        if split:
            groups[split].append(entry)
    manifest = dict(schema="westward.d1-focused.v2", corpus=root.name, validationRoads=VALIDATION_ROADS,
                    testSeed=TEST_SEED, splits={})
    seen = set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "release"
        for split in ("train", "validation", "test"):
            folder = stage/split
            (folder/"images").mkdir(parents=True)
            selected = choose(groups[split])
            counts = Counter(r["teacher"] != r["label"] for r, _, _ in selected)
            if not counts[True] or not counts[False]:
                raise ValueError(f"Missing corrections or safety decisions in {split}")
            labels, scenarios, corrections = Counter(), Counter(), Counter()
            with (folder/"rows.jsonl").open("w") as out, (folder/"evidence.jsonl").open("w") as audit:
                for row, proof, image in sorted(selected, key=lambda item: item[1]["case"]):
                    changed = row["label"] != row["teacher"]
                    if row["pixels"] in seen:
                        raise ValueError("Repeated or overlapping camera input")
                    seen.add(row["pixels"])
                    with Image.open(image) as im:
                        if im.mode != "RGB" or hashlib.sha256(im.tobytes()).hexdigest() != row["pixels"]:
                            raise ValueError("Camera digest mismatch")
                    if changed:
                        corrections[row["label"]] += 1
                    labels[row["label"]] += 1
                    scenarios[proof["scenario"]] += 1
                    row["sampleWeight"] = 1.0
                    shutil.copyfile(image, folder/row["image"])
                    out.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
                    audit.write(json.dumps(proof, allow_nan=False, separators=(",", ":"))+"\n")
            if split == "train":
                manifest["lossBalance"] = balance_training(stage)
            manifest["splits"][split] = dict(rows=len(selected), corrected=counts[True], corrections=corrections,
                labels=labels, scenarios=scenarios, seeds=sorted({e["seed"] for _, e, _ in selected}),
                rowsSHA256=hashlib.sha256((folder/"rows.jsonl").read_bytes()).hexdigest(),
                evidenceSHA256=hashlib.sha256((folder/"evidence.jsonl").read_bytes()).hexdigest())
        dump(stage/"manifest.json", manifest)
        shutil.copyfile(review, stage/"review.json")
        shutil.copyfile(Path(__file__).with_name("FOCUSED_DATASET.md"), stage/"README.md")
        stage.rename(destination)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "experiments", "review", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.root, args.experiments, args.review, args.destination), indent=2))
