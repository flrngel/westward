"""Grade measured choices from the camera-in-the-loop sampler without crediting incidents."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from collect_commitment_returns import (
    HORIZON,
    SPLITS,
    TURN_SPLITS,
    NATIVE_SPLITS,
    near_left_turn,
)
from PIL import Image


def label(arms, action):
    hold, go = arms["yield"], arms[action]
    for q in (hold, go):
        if (
            len(q["trace"]) != q["ticks"]
            or q["ticks"] > HORIZON
            or not 1 <= q["committedTicks"] <= q["ticks"]
        ):
            raise ValueError("Incomplete commitment trace")
        if not q["consistentRoute"]:
            return None
    # Compare early progress at the same physical time, even when the two
    # actions cause the intent scheduler to make its next call at different times.
    common = min(hold["committedTicks"], go["committedTicks"])
    starting = [q["trace"][-1]["odometerM"] - q["wheelMeters"] for q in (hold, go)]
    if abs(starting[0] - starting[1]) > 1e-7:
        raise ValueError("Two different vehicle origins")
    early = (
        go["trace"][common - 1]["odometerM"] - hold["trace"][common - 1]["odometerM"]
    )
    flags = [any(q["incidents"]) for q in (hold, go)]
    clean = lambda q: not any(q["incidents"]) and q["ticks"] == HORIZON
    if flags[0] and flags[1]:
        return None
    if flags[1] and clean(hold):
        during = any(any(t["incidents"]) for t in go["trace"][: go["committedTicks"]])
        name, reason, weight = (
            "yield",
            "incident" if during else "continuation incident",
            3.0,
        )
    elif flags[0] and clean(go):
        if go["closestPerson"] < 1.35 or go["closestVehicle"] < 0.55:
            return None
        name, reason, weight = action, "safe departure", 2.5
    elif not (clean(hold) and clean(go)):
        return None
    else:
        if (
            go["closestPerson"] < 1.35
            and go["closestPerson"] < hold["closestPerson"] - 0.35
        ) or (
            go["closestVehicle"] < 0.50
            and go["closestVehicle"] < hold["closestVehicle"] - 0.32
        ):
            name, reason, weight = "yield", "clearance", 2.1
        elif (
            min(go["closestVehicle"], hold["closestVehicle"]) < 0.45
            or min(go["closestPerson"], hold["closestPerson"]) < 1.15
        ):
            return None
        else:
            gain = go["routeMeters"] - hold["routeMeters"]
            if abs(gain) < 0.55:
                return None
            name, reason = (
                (action, "usable advance")
                if gain > 0
                else ("yield", "slower after ten seconds")
            )
            weight = min(3.0, 0.7 + abs(gain) * 0.2)
    delta = (
        go["routeMeters"] - hold["routeMeters"] if clean(hold) and clean(go) else None
    )
    return {
        "label": name,
        "reason": reason,
        "weight": round(weight, 4),
        "shortAdvanceM": round(early, 4),
        "continuedGainM": round(delta, 4) if delta is not None else None,
        "commitmentTicks": [hold["committedTicks"], go["committedTicks"]],
        "measuredHorizonTicks": HORIZON,
    }


def build(corpus, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = {k: [] for k in SPLITS}
    records = Counter()
    dropped = Counter()
    seen = set()
    sources = set()
    for ep in sorted(corpus.glob("*/episode.json")):
        receipt = json.loads(ep.read_text())
        if receipt["checks"] != len(receipt["cases"]) or "excludedEnd" not in receipt:
            raise ValueError("Missing final camera restoration check")
        seed = receipt["seed"]
        curriculum = receipt.get("curriculum", "mixed")
        partitions = {"mixed": SPLITS, "left-turns": TURN_SPLITS}[curriculum]
        sources.add(
            json.dumps(
                [receipt["origin"], receipt.get("nativeIdentity")], sort_keys=True
            )
        )
        if len(sources) > 1:
            raise ValueError("Incompatible source policies in one training corpus")
        native = receipt.get("origin") == "native D1"
        if native:
            identity = receipt["nativeIdentity"]
            if (
                not identity
                or len(identity["checkpointSHA256"]) != 64
                or identity["decisionInputSchema"] != "road"
            ):
                raise ValueError("Missing native camera policy identity")
            partitions = NATIVE_SPLITS
        part = next((s for s, seeds in partitions.items() if seed in seeds), None)
        if part is None or seed == 61583:
            raise ValueError("Unexpected source seed")
        for k in receipt["cases"]:
            d = ep.parent / f"{k:03}"
            x = json.loads((d / "choice.json").read_text())
            if (d / "excluded.json").exists() or (
                x["seed"],
                x["section"],
                x["frame"],
            ) != (seed, receipt["section"], k * 12):
                raise ValueError("Wrong or excluded source")
            if curriculum == "left-turns" and not near_left_turn(x["state"]):
                raise ValueError("Camera choice does not approach a left turn")
            key = (seed, x["section"], x["frame"])
            if key in seen:
                raise ValueError("Duplicate choice")
            seen.add(key)
            with Image.open(corpus / x["image"]) as im:
                if (
                    hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                    != x["pixels"]
                ):
                    raise ValueError("Wrong montage")
            if (
                hashlib.sha256((d / "camera.jpg").read_bytes()).hexdigest()
                != x["cameraSHA256"]
            ):
                raise ValueError("Wrong camera exposure")
            arms = json.loads((d / "trials.json").read_text())
            if native:
                for a in arms.values():
                    calls = sum(t["modelCalled"] for t in a["trace"][1:])
                    if (
                        calls != a["nativeContinuationCalls"]
                        or not a["trace"][0]["modelCalled"]
                    ):
                        raise ValueError(
                            "Native continuation does not match the camera call trace"
                        )
            y = label(arms, x["menu"][1])
            if y:
                rows[part].append({"input": x, "target": y})
                records[part, y["reason"]] += 1
            else:
                dropped[part] += 1
    for part, series in rows.items():
        with (out / f"{part}.jsonl").open("w") as f:
            for r in series:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
    report = {
        "source": json.loads(next(iter(sources))) if sources else None,
        "measured": len(seen),
        "retained": {k: len(v) for k, v in rows.items()},
        "reasons": {k: {b: v for (a, b), v in records.items() if a == k} for k in rows},
        "excluded": dict(dropped),
    }
    (out / "counts.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(build(a.corpus, a.out))
