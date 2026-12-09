"""Build preference targets from matched short actions and a shared driving continuation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image

SPLITS = {
    11003: "train",
    13901: "train",
    18211: "train",
    22307: "train",
    26513: "validation",
    30703: "validation",
    35419: "test",
    39047: "test",
}


def records(p):
    return [json.loads(z) for z in p.read_text().splitlines() if z]


def incident(r):
    return any(r[k] for k in ("disabled", "collisions", "contacts", "red", "off"))


def short_preference(action, a, b, frames):
    if a["frames"] != frames or a["endSpeed"] > 0.09 or incident(a):
        return None
    bad = incident(b)
    if bad:
        return "yield", "incident"
    if b["frames"] != frames or b["endSpeed"] > 0.09:
        return None
    if (b["minimum"] < 0.50 and b["minimum"] < a["minimum"] - 0.32) or (
        b["minPerson"] < 1.35 and b["minPerson"] < a["minPerson"] - 0.42
    ):
        return "yield", "clearance"
    delta = b["progress"] - a["progress"]
    if (
        delta >= 0.44
        and b["earlyProgress"] >= 0.32
        and b["minimum"] > 0.95
        and b["minPerson"] > 2.2
        and b["drift"] <= max(0.84, a["drift"] + 0.18)
    ):
        return action, "usable advance"
    return None


def continuation_status(arm):
    p, q = arm["prefix"], arm["onward"]
    if incident(p):
        return "incident"
    if p["frames"] != 48 or not q or q.get("invalid"):
        return "incomplete"
    if incident(q):
        return "incident"
    return "clean" if q.get("frames") == 1440 else "incomplete"


def continuation_value(pair):
    if not all(continuation_status(a) == "clean" for a in pair):
        return None
    return pair[1]["station"] - pair[0]["station"]


def target_for(action, short, follow, long=None):
    a, b = short
    pref = short_preference(action, a, b, 240)
    if not pref:
        return None
    label, reason = pref
    reward = continuation_value(follow)
    early = b["progress"] - a["progress"]
    later = short_preference(action, *long, 324) if long else None
    # A 2.2 s failure does not retroactively make a safe 0.8 s commitment unsafe.
    # Keep the later hazard as a distinct evaluation tag.
    warning = bool(later and later[0] == "yield" and label != later[0])
    scale = 1.0
    if label == "yield":
        scale = 1.75 if reason == "incident" else 1.25
    elif continuation_status(follow[1]) != "clean":
        if (
            continuation_status(follow[0]) == "clean"
            and continuation_status(follow[1]) == "incident"
        ):
            label, reason, scale = "yield", "continuation incident", 1.75
        else:
            return None
    elif reward is None:
        scale = 0.62
    elif reward < -2.5:
        label, reason, scale = "yield", "slower after 24 seconds", 1.0
    elif reward <= 0.35:
        scale = 0.38
    else:
        scale = min(2.4, 1.0 + 0.15 * reward)
    return dict(
        label=label,
        reason=reason,
        weight=round(scale, 4),
        shortAdvanceM=round(early, 4),
        continuedGainM=None if reward is None else round(reward, 4),
        laterWarning=warning,
    )


def build(corpus, output, *, partial=False):
    corpus = corpus.resolve()
    output.mkdir(parents=True, exist_ok=True)
    groups = {k: [] for k in ("train", "validation", "test")}
    stats = Counter()
    episodes = Counter()
    for p in sorted(corpus.iterdir()):
        if not (p / "receipt.json").exists():
            continue
        if not ((p / "paired.jsonl").exists() and (p / "continued.jsonl").exists()):
            if partial:
                continue
            raise ValueError(f"Incomplete physical evaluation {p.name}")
        rec = json.loads((p / "receipt.json").read_text())
        seed = rec["seed"]
        split = SPLITS[seed]
        episodes[seed] += 1
        if rec["source"] != "camera exploration policy" or rec["density"] != "moderate":
            raise ValueError("Unexpected exploration behavior")
        cases, paired, follow = [
            records(p / f) for f in ("choices.jsonl", "paired.jsonl", "continued.jsonl")
        ]
        if rec["choices"] != len(cases):
            raise ValueError("Incomplete case list")
        for r, z, f in zip(cases, paired, follow, strict=True):
            key = r["frame"]
            n = tuple(r["menu"])
            stats[split, "sampled"] += 1
            if not (
                key == z["frame"] == f["frame"]
                and r["pixels"] == z["pixels"] == f["pixels"]
                and r["exposureSHA256"] == z["exposureSHA256"] == f["exposureSHA256"]
                and n == tuple(r["state"]["feasiblePaths"])
            ):
                raise ValueError("Mismatched fork source")
            with Image.open(corpus / r["image"]) as im:
                if (
                    hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                    != r["pixels"]
                ):
                    raise ValueError("Corrupt camera montage")
            if (
                hashlib.sha256((p / f"{key:06}.jpg").read_bytes()).hexdigest()
                != r["exposureSHA256"]
            ):
                raise ValueError("Corrupt raw camera sheet")
            target = target_for(n[1], z["4"], f["follow"], z["11"])
            if not target:
                continue
            inputs = {
                k: r[k]
                for k in (
                    "seed",
                    "section",
                    "frame",
                    "image",
                    "pixels",
                    "state",
                    "query",
                    "menu",
                )
            }
            groups[split].append({"input": inputs, "target": target})
            stats[split, target["reason"]] += 1
    if not partial and (set(episodes) != set(SPLITS) or set(episodes.values()) != {7}):
        raise ValueError("Incomplete fresh-seed split")
    for split, rr in groups.items():
        with (output / f"{split}.jsonl").open("w") as h:
            for r in rr:
                h.write(json.dumps(r, separators=(",", ":")) + "\n")
    summary = dict(
        episodes=dict(episodes),
        counts={k: len(v) for k, v in groups.items()},
        labels={k: {b: v for (a, b), v in stats.items() if k == a} for k in groups},
    )
    (output / "counts.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("corpus", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--partial", action="store_true")
    p = a.parse_args()
    print(build(p.corpus, p.output, partial=p.partial))
