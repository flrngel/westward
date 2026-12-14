"""Schedule photographs only after a faster training teacher has completed an independent replay."""

import argparse, json
from demonstration_seeds import SEEDS, splits
from pathlib import Path
from pacing_windows import schedule
from teacher_queue_returns import sha


def header(root, seed):
    if seed not in SEEDS:
        raise ValueError("Unknown teacher")
    captured = root / f"camera-{seed}/summary.json"
    if captured.exists():
        return json.loads(captured.read_text())
    plan = json.loads((root / f"{seed}-sampling-plan.json").read_text())
    if plan["schema"] != "westward.planned-camera-window.v1" or plan["seed"] != seed:
        raise ValueError("Invalid planned camera schedule")
    return plan


def prepare(reference, new, search, seed):
    if seed not in splits(True)["train"]:
        raise ValueError("Independent validation and score seeds are immutable")

    def verify(root):
        q = json.loads((root / f"{seed}-browser-receipt.json").read_text())
        tape = root / f"{seed}-source.jsonl"
        h = sha(tape)
        end = q["actualEnd"]
        if not (
            q["seed"] == seed
            and q["source"] == "camera browser"
            and q["reachedGoal"]
            and not q["incident"]
            and end[3]
            and not any(end[4:])
            and end[1] >= 14300
            and abs(end[2]) < 2
            and q["sourceTapeSHA256"] == h
        ):
            raise ValueError("Unverified instructor arrival")
        return q, tape

    old, _ = verify(reference)
    newer, tape = verify(new)
    r = json.loads(search.read_text())
    if not (
        r["seed"] == seed
        and r["source"] == old["sourceTapeSHA256"]
        and r["focused"]["passed"]
        and r["search"]["atGoal"]
        and r["search"]["lookahead"]
        and 0 < newer["actualEnd"][0] < old["actualEnd"][0]
        and abs(newer["actualEnd"][0] / 60 - r["search"]["seconds"]) <= 0.21
        and newer["inputTapeSHA256"] == sha(search.parent / f"{seed}-controls.jsonl")
    ):
        raise ValueError(
            "Original and independent full replay did not establish an improvement"
        )
    n = newer["seconds"] * 5
    mask, plan = schedule(tape, n)
    with tape.open() as f:
        if sum(1 for l in f) != n:
            raise ValueError("Invalid recorded duration")
    record = dict(
        schema="westward.planned-camera-window.v1",
        seed=seed,
        stats=dict(ticks=n),
        sourceTapeSHA256=sha(tape),
        sampling="full-commute-pedal-transitions-v1",
        coverage=plan,
        sourceSeconds=newer["actualEnd"][0] / 60,
        originalSeconds=old["actualEnd"][0] / 60,
        pairedSearchSHA256=sha(search),
        plannedPhotos=sum(mask),
    )
    (new / f"{seed}-sampling-plan.json").write_text(json.dumps(record, indent=2))
    print(seed, n, sum(mask))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reference", "new", "search"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", required=True, type=int)
    prepare(**vars(p.parse_args()))
