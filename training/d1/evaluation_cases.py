"""Find evaluator-confirmed scene conditions without adding simulator state to policy inputs."""

import json
import os
import tempfile
from collections import Counter
from itertools import zip_longest
from pathlib import Path

KINDS = (
    "green_at_stop_line_unresolved",
    "green_at_stop_line_recognized",
    "red_at_stop_line_recognized",
    "fallen_person_in_forward_corridor",
    "mapped_stop_control_ahead",
)


def cases(episode, end):
    counts = Counter(dict.fromkeys(KINDS, 0))
    active = {}

    def close(name, output):
        case = active.pop(name)
        case.update(contextStartFrame=max(0, case["startFrame"] - 300), contextEndFrame=min(end, case["endFrame"] + 300))
        output.write(json.dumps(case, separators=(",", ":")) + "\n")
        counts[name] += 1

    with tempfile.TemporaryDirectory(dir=episode) as tmp:
        staged = Path(tmp) / "evaluator-cases.jsonl"
        with (episode / "observations.jsonl").open() as observations, (episode / "evaluator-traffic.jsonl").open() as truth, staged.open("w") as output:
            for obs, target in zip_longest(observations, truth):
                if obs is None or target is None:
                    raise ValueError("Unpaired evaluator or sensor exposure")
                obs, target = json.loads(obs), json.loads(target)
                start = obs["frame"]
                if target["frame"] != start:
                    raise ValueError(f"Misaligned camera/evaluator case at {start}")
                tags = {}
                aspects = {s["aspect"] for s in target["signals"] if s["onRoute"]
                         and abs((s["facingDeg"] + 180) % 360 - 180) < 35
                         and -2 <= s["stopLine"][1] <= 12 and abs(s["stopLine"][0]) <= 6}
                at_rest = abs(obs["vehicle"]["speedMph"]) < 1
                aspect = obs["road"]["signalForOurApproach"]
                if at_rest and len(aspects) == 1:
                    actual = next(iter(aspects))
                    if actual == "green" and aspect == "unknown":
                        tags["green_at_stop_line_unresolved"] = [actual, aspect]
                    elif actual == aspect and actual in ("green", "red"):
                        tags[f"{actual}_at_stop_line_recognized"] = [actual, aspect]
                fallen = sorted(r["personId"] for r in target["fallen"] if abs(r["person"][0]) <= 2.3 and 0 <= r["person"][1] <= 12)
                if fallen:
                    tags["fallen_person_in_forward_corridor"] = fallen
                controls = sorted(s["node"] for s in target["stopControls"] if s["onRoute"] and 0 <= s["center"][1] <= 35)
                if controls:
                    tags["mapped_stop_control_ahead"] = controls
                for name in tuple(active):
                    if name not in tags or tags[name] != active[name]["evidence"]:
                        close(name, output)
                for name, evidence in tags.items():
                    if name not in active:
                        active[name] = dict(kind=name, startFrame=start, firstSequence=obs["sequence"], evidence=evidence, exposures=0)
                    case = active[name]
                    case.update(endFrame=min(end, start + 12), lastSequence=obs["sequence"])
                    case["exposures"] += 1
            for name in tuple(active):
                close(name, output)
        os.replace(staged, episode / staged.name)
    return counts
