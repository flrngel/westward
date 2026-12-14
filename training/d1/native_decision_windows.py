"""Build factual fixed-horizon returns from native camera-policy drives on independent traffic."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from drivers.local_vision.action_values import NAMES, traffic_pacing
from drivers.local_vision.wheel_forecast import xstate

HORIZONS = (3, 10, 30)
SEEDS = (8421, 17389, 29443)


def scene_input(s):
    # No part of this vector identifies the action the driver will eventually take.
    # Decode all currently available controls so the compared arms see one context.
    offers = s["feasiblePaths"]
    return np.r_[
        xstate(s),
        np.asarray(
            [
                [1.0, p["targetMph"] * 0.44704, *p["inThreeSecondsM"]]
                if (p := offers.get(n)) is not None
                else [0.0, 0.0, 0.0, 0.0]
                for n in NAMES
            ]
        ).ravel(),
    ].astype("f4")


def make(corpus, out):
    out.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        offers = []
        states = []
        labels = []
        positions = []
        actions = []
        hashes = []
        for section, g in enumerate(
            json.loads((corpus / str(seed) / "sections.json").read_text())["segments"]
        ):
            src = corpus / g["directory"]
            meta = json.loads((src / "drive.result.json").read_text())
            if meta["seed"] != seed:
                raise ValueError("Wrong traffic source")
            # These older logs record signal events per action interval. Exclude a
            # section with a red crossing rather than guessing its physical tick.
            with (src / "episodes/outcomes.jsonl").open() as outcomes:
                if any(
                    (v := json.loads(line))["window"] == "intent" and v["redCrossings"]
                    for line in outcomes
                ):
                    raise ValueError("A factual route has an unresolved red crossing")
            tape = []
            sample = []
            digest = hashlib.sha256()
            with (src / "drive.jsonl").open("rb") as f:
                for line in f:
                    digest.update(line)
                    r = json.loads(line)
                    q = r["operator"]
                    s = r["modelInput"]
                    iv = r["decisionInterval"]
                    idx = len(tape)
                    if r["observationFrame"] != idx * 12:
                        raise ValueError("Unexpected native control clock")
                    bad = bool(
                        q["collisions"]
                        or q["contacts"]["contacts"]
                        or q["contacts"]["peopleHit"]
                        or q["disabled"]
                        or q["motion"] != "road"
                    )
                    tape.append((q["remainingM"], bad, q["atGoal"]))
                    if bad or q["atGoal"]:
                        break
                    chosen = iv["maneuver"]
                    if (
                        not iv["modelCalled"]
                        or iv["authority"] != "model"
                        or chosen not in NAMES
                        or not traffic_pacing(s)
                    ):
                        continue
                    m = s["feasiblePaths"]
                    if (
                        chosen not in m
                        or "yield" not in m
                        or not any(n != "yield" and n in NAMES for n in m)
                    ):
                        continue
                    if sample and idx - sample[-1][0] < 4:
                        continue
                    inp = scene_input(s)
                    sample.append(
                        (
                            idx,
                            inp,
                            NAMES.index(chosen),
                            [int(n in m) for n in NAMES],
                            r["observation"]["routeEstimate"]["stationM"],
                        )
                    )
            hashes.append(digest.hexdigest())
            # The observation precedes its action. Use the wheel/route progress before that
            # action as origin, and stop the return at a real terminal incident or arrival.
            for idx, x, act, mask, station in sample:
                if idx == 0 or (
                    idx + 5 * max(HORIZONS) > len(tape) and not any(tape[-1][1:])
                ):
                    continue
                a = tape[idx - 1][0]
                rr = [tape[min(len(tape) - 1, idx + 5 * h - 1)] for h in HORIZONS]
                states.append(x)
                actions.append(act)
                offers.append(mask)
                labels.append([*(a - v[0] for v in rr), *(int(v[1]) for v in rr)])
                positions.append([section, idx * 12, station])
        path = out / f"{seed}.npz"
        np.savez_compressed(
            path,
            x=np.stack(states),
            y=np.asarray(labels, "f4"),
            choices=np.asarray(actions, "i1"),
            offers=np.asarray(offers, "i1"),
            loc=np.asarray(positions),
            source=np.asarray(hashes),
        )
        print(
            seed,
            len(labels),
            np.bincount(actions, minlength=len(NAMES)).tolist(),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    make(a.corpus, a.out)
