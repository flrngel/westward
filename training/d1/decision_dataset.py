"""Export supervised native D1 maneuver decisions from the multi-seed episode corpus."""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@dataclass(frozen=True, slots=True)
class Traffic:
    gap: float
    person: float
    lead: float
    phase: str
    line: float
    stop: bool


def traffic(row):
    # Use footprints, including crosswise vehicles. All distances are measured
    # from the ego centre; subtract the ego half-length for bumper clearance.
    gap = person = lead = math.inf
    for actor in row["actors"]:
        x, z = actor["center"]
        a = math.radians(actor["axisDeg"])
        w, length = actor["widthM"] / 2, actor["lengthM"] / 2
        side = abs(math.cos(a)) * w + abs(math.sin(a)) * length
        along = abs(math.sin(a)) * w + abs(math.cos(a)) * length
        if abs(x) <= 1.35 + side and z + along >= 0:
            distance = max(0, z - along - 2.4)
            gap = min(gap, distance)
            if actor["kind"] in ("car", "truck", "bus", "van") and abs(math.sin(a)) < 0.42 and math.cos(a) > 0:
                lead = min(lead, distance)
            if actor["kind"] in ("pedestrian", "bike"):
                person = min(person, distance)
    for a in row["fallen"]:
        x, z = a["person"]
        if abs(x) <= 2.2 and z >= -0.5:
            person = min(person, max(0, z - 2.8))
    lights = sorted((s["stopLine"][1], s["aspect"]) for s in row["signals"]
                    if s["onRoute"] and abs((s["facingDeg"] + 180) % 360 - 180) < 35
                    and abs(s["stopLine"][0]) <= 7 and s["stopLine"][1] >= -1)
    line = lights[0][0] if lights else math.inf
    phases = {phase for z, phase in lights if z < line + 6}
    stop = any(s["onRoute"] and 0 <= s["center"][1] < 38 for s in row["stopControls"])
    return Traffic(min(person, gap), person, lead, next(iter(phases)) if len(phases) == 1 else "unknown", line, stop)


def clean(outcome):
    return (outcome["complete"] and not outcome["disabled"]
            and all(outcome[key] == 0 for key in ("collisions", "peopleHit", "redCrossings", "offRoadSeconds", "contacts")))


def paired_targets(root):
    targets = {}
    for ref in json.loads((root / "matched-decisions.json").read_text())["pairs"]:
        p = json.loads((root / ref["path"]).read_text())
        trials = {t["action"]: t["outcome"] for t in p["trials"]}
        if (set(trials) == {"yield", "creep"} and all(clean(v) for v in trials.values())
                and trials["yield"]["remainingMAtEnd"] - trials["creep"]["remainingMAtEnd"] >= 0.5):
            targets[p["caseSHA256"]] = ref["path"]
    return targets


def target(event, outcome, horizon, pairs):
    state = event["state"]
    road, history = state["road"], state["temporal"]
    choices = event["query"]["maneuver"]["criteria"]
    speed = abs(state["vehicle"]["speedMph"])
    visible = road["signalForOurApproach"]
    current = horizon[0]
    if event["caseSHA256"] in pairs and "creep" in choices:
        return "creep", "cautious_restart", "paired_outcome"
    if state["vehicle"]["gear"] != "D" or not clean(outcome):
        return None
    if ("yield" in choices and speed < 1.5 and not road["clearingIntersection"]
            and visible == "red" and all(h.phase == "red" and h.line < 8 for h in horizon[:5])):
        return "yield", "red_light_hold", "traffic_rule"
    camera_gap = history["frontGapM"]
    inhibits = any(a["conflictsWith"] for a in state["nearbyRoadUsers"])
    if ("yield" in choices and speed < 3 and (inhibits or camera_gap is not None and camera_gap < 6)
            and all(h.gap < 4 for h in horizon[:5])):
        return "yield", "occupied_path_hold", "traffic_rule"
    if ("approach_stop" in choices and speed >= 3 and 5 <= current.line <= 60
            and current.phase == visible and visible in ("red", "amber")
            and not road["clearingIntersection"] and not road["continueOnAmber"] and current.gap > 6):
        return "approach_stop", "signal_approach", "traffic_rule"
    if ("slow_for_traffic" in choices and speed >= 4 and camera_gap is not None
            and 4 <= camera_gap <= 22 and 4 <= current.lead <= 22 and current.lead <= current.gap + 1 and current.person > 12
            and road["constraint"] and not (current.line < 25 and current.phase != "green")):
        return "slow_for_traffic", "following_traffic", "traffic_rule"

    # When the lead is stationary, the proposed path must still leave three
    # metres of bumper clearance. Never infer a moving lead from a single box.
    if (camera_gap is not None and 6 < current.lead < 35 and current.lead <= current.gap + 1
            and abs(current.lead - camera_gap) < 5 and current.person > 18
            and current.line > 40 and not current.stop):
        for maneuver in ("approach_stop", "slow_for_traffic", "proceed"):
            plan = state["feasiblePaths"].get(maneuver)
            if not plan or any(maneuver in a["conflictsWith"] for a in state["nearbyRoadUsers"]):
                continue
            x, travel = plan["inThreeSecondsM"]
            room = min(current.lead, camera_gap)
            if abs(x) < 1 and 1.5 < travel <= room - 3 and min(h.lead for h in horizon[:5]) > 5:
                scenario = "queue_approach" if maneuver == "approach_stop" else "following_traffic"
                return maneuver, scenario, "traffic_rule"

    # Grant a release only when sensors support open pavement and the recorded
    # traffic stays clear. A light changing or an unseen crossing is ambiguous.
    strips = road["forwardStripSurface"][:2]
    clear_surface = len(strips) == 2 and all(
        s["livePavementFraction"] >= 0.75 and s["occludedFraction"] < 0.20 for s in strips)
    road_clear = all(h.gap > 15 and h.person > 20 and not h.stop and
                     (h.line > 40 or visible == "green" and h.phase == "green") for h in horizon)
    sensor_clear = (clear_surface and road["constraint"] is None and not road["visibleCrosswalk"]
                    and (camera_gap is None or camera_gap > 16)
                    and visible not in ("red", "amber") and not any(
                        set(a["conflictsWith"]) & {"proceed", "creep"} for a in state["nearbyRoadUsers"]))
    if road_clear and sensor_clear:
        if speed < 3:
            if "proceed" in choices and (road["location"] == "road segment" or visible == "green"):
                scenario = "green_release" if visible == current.phase == "green" and current.line < 25 else "clear_restart"
                return "proceed", scenario, "traffic_rule"
            if "creep" in choices and "proceed" not in choices and road["occludedSides"]:
                return "creep", "cautious_restart", "traffic_rule"
        if speed >= 3 and "proceed" in choices and road["location"] == "road segment":
            if current.gap > max(24, speed * 0.9) and outcome["distanceM"] >= 3:
                return "proceed", "clear_cruise", "traffic_rule"

    # Retain ordinary demonstrated maneuvers only with corresponding scene
    # evidence, sustained initial intent and a clean, progressing continuation.
    chosen = event["observedManeuver"]
    if outcome["distanceM"] < 2 or outcome["routeProgressM"] is None or outcome["routeProgressM"] < 1:
        return None
    if (chosen == "creep" and current.line > 18 and min(h.gap for h in horizon[:5]) > 5
            and (road["occludedSides"] or road["location"] == "intersection")
            and speed < 5 and abs(state["feasiblePaths"]["creep"]["targetMph"]) <= 4):
        return chosen, "limited_visibility_creep", "successful_execution"
    if chosen == "approach_stop" and road["constraint"] and current.line < 55 and visible == current.phase == "red":
        return chosen, "signal_approach", "successful_execution"
    if chosen == "slow_for_traffic" and current.gap < 30 and road["constraint"]:
        return chosen, "following_traffic", "successful_execution"
    return None


def candidates(directory, pairs):
    physical = {r["frame"]: traffic(r) for r in rows(directory / "evaluator-traffic.jsonl")}
    outcomes = {}
    intents = {}
    for o in rows(directory / "outcomes.jsonl"):
        (outcomes if o["window"] == "next_3s" else intents)[o["sequence"]] = o
    for e in rows(directory / "events.jsonl"):
        if e["authority"] != "model" or set(e["query"]) != {"maneuver"} or len(e["feasible"]) < 2:
            continue
        o = outcomes[e["sequence"]]
        if not o["complete"] or o["distanceM"] is None:
            continue
        frame = e["startFrame"]
        horizon = [physical[f] for f in range(frame, frame + 180, 12)]
        label = target(e, o, horizon, pairs)
        if not label:
            continue
        action, scenario, source = label
        if source == "successful_execution" and intents[e["sequence"]]["endFrame"] - frame < 36:
            continue
        answer = e["modelResponse"]["maneuver"]
        if action != answer["choice"] and source != "paired_outcome":
            # Do not teach arbitrary distinctions between two commands that
            # both stop in place or follow essentially the same trajectory.
            paths = e["state"]["feasiblePaths"]
            if math.dist(paths[action]["inThreeSecondsM"], paths[answer["choice"]]["inThreeSecondsM"]) < 0.75:
                continue
        if action not in e["feasible"] or set(answer["probabilities"]) != set(e["query"]["maneuver"]["criteria"]):
            raise ValueError(f"Native choice mismatch at {directory}:{frame}")
        yield dict(frame=frame, sequence=e["sequence"], label=action, scenario=scenario, source=source,
                   teacher=answer["choice"], pixels=e["modelViewSHA256"], case=e["caseSHA256"],
                   # Only used for sampling and audit, never included in the D1 state.
                   remaining=o["remainingMAtEnd"], outcome=o,
                   trafficEvidence=dict(phase=horizon[0].phase, stopLineM=finite(horizon[0].line),
                       bumperGapM=finite(horizon[0].gap), leadGapM=finite(horizon[0].lead),
                       minimumGapOver3sM=finite(min(h.gap for h in horizon))))


def finite(distance):
    return round(distance, 2) if math.isfinite(distance) else None


def training_weights(selected):
    frequency = Counter(r["scenario"] for r in selected)
    weights = {}
    for r in selected:
        balance = min(4.0, math.sqrt(len(selected) / frequency[r["scenario"]]))
        weights[r["case"]] = balance * (2 if r["label"] != r["teacher"] else 1)
    average = sum(weights.values()) / len(weights)
    return {key: round(weight / average, 6) for key, weight in weights.items()}


def select(pool):
    # Favor measured interventions and corrections before nearby repeats.
    # Per-location quotas keep a two-minute stop from becoming a hundred labels.
    pool.sort(key=lambda r: (r["source"] != "paired_outcome", r["teacher"] == r["label"], r["case"]))
    locations = Counter()
    frames = defaultdict(list)
    selected = []
    for r in pool:
        key = (r["scenario"], int(r["remaining"] // 100))
        scene = (r["directory"], r["scenario"])
        if locations[key] >= 8 or any(abs(r["frame"] - old) < 180 for old in frames[scene]):
            continue
        locations[key] += 1
        frames[scene].append(r["frame"])
        selected.append(r)
    return selected


def build(root, destination):
    if destination.exists():
        raise FileExistsError(destination)
    index = json.loads((root / "spatial-probes.json").read_text())["allEpisodeSplits"]
    pairs = paired_targets(root)
    manifest = dict(schema="westward.d1-native-supervision.v1", corpus=root.name, splits={})
    seeds, pixels = set(), set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for split in ("train", "validation", "test"):
            sources = index[split]
            split_seeds = {p["seed"] for p in sources}
            if split_seeds & seeds:
                raise ValueError("Overlapping traffic seeds")
            seeds.update(split_seeds)
            pool = []
            for src in sources:
                for r in candidates(root / src["episode"], pairs):
                    pool.append(dict(r, directory=src["episode"], seed=src["seed"]))
            chosen = defaultdict(dict)
            for r in select(pool):
                if r["pixels"] not in pixels:
                    chosen[r["directory"]][r["frame"]] = r
                    pixels.add(r["pixels"])
            weights = training_weights([r for group in chosen.values() for r in group.values()]) if split == "train" else {}
            folder = stage / split
            (folder / "images").mkdir(parents=True)
            counts, corrections, scenarios, by_source = Counter(), Counter(), Counter(), Counter()
            with (folder / "rows.jsonl").open("w") as out, (folder / "evidence.jsonl").open("w") as audit:
                for name, wanted in sorted(chosen.items()):
                    for e in rows(root / name / "events.jsonl"):
                        r = wanted.get(e["startFrame"])
                        if r is None:
                            continue
                        img = root / name / e["image"]
                        with Image.open(img) as im:
                            if im.mode != "RGB" or hashlib.sha256(im.tobytes()).hexdigest() != r["pixels"]:
                                raise ValueError(f"Model image mismatch at {img}")
                        path = f"images/{r['case']}.png"
                        shutil.copyfile(img, folder / path)
                        native = dict(frame=r["frame"], state=e["state"], query=e["query"], image=path,
                                      pixels=r["pixels"], label=r["label"], source=r["source"], teacher=r["teacher"],
                                      teacherDistribution=e["modelResponse"]["maneuver"]["probabilities"],
                                      teacherMix=0.25 if r["source"] == "successful_execution" else 0.0)
                        if weights:
                            native["sampleWeight"] = weights[r["case"]]
                        evidence = dict(r, pairedExperiment=pairs.get(r["case"]))
                        out.write(json.dumps(native, separators=(",", ":"), allow_nan=False) + "\n")
                        audit.write(json.dumps(evidence, separators=(",", ":"), allow_nan=False) + "\n")
                        counts[r["label"]] += 1
                        scenarios[r["scenario"]] += 1
                        by_source[r["source"]] += 1
                        if r["teacher"] != r["label"]:
                            corrections[r["scenario"]] += 1
            if not sum(corrections.values()):
                raise ValueError(f"No corrected decisions in {split}")
            manifest["splits"][split] = dict(seeds=sorted(split_seeds), rows=scenarios.total(), labels=counts,
                scenarios=scenarios, sources=by_source, corrected=corrections.total(), correctionsByScenario=corrections,
                rowsSHA256=hashlib.sha256((folder / "rows.jsonl").read_bytes()).hexdigest())
        dump(stage / "manifest.json", manifest)
        shutil.copyfile(Path(__file__).with_name("DECISION_DATASET.md"), stage / "README.md")
        stage.rename(destination)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.corpus, args.output)
