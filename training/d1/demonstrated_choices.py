"""Prepare exact native D1 answer-slot features for measured driving demonstrations."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from check_focus import frozen_model
from demonstration_seeds import splits
from reuse_answer_slots import load_partial
from local_fit import capture, infer

from drivers.local_vision.action_values import NAMES, eligible
from drivers.local_vision.drive import REVISION
from drivers.local_vision.memory_pressure import (
    FOOTPRINT_LIMIT,
    footprint,
    require_headroom,
)

SPLITS = splits()


def build(corpus, out, *, motion_targets=False, extended=False):
    out.mkdir(parents=True, exist_ok=True)
    for split, seeds in splits(extended).items():
        rows = []
        for seed in seeds:
            folder = corpus / f"camera-{seed}"
            receipt = json.loads((folder / "summary.json").read_text())
            ticks = receipt["stats"]["ticks"]
            tape = corpus / f"{seed}-source.jsonl"
            if receipt.get("sampling") in (
                "onboard-event-windows-v1",
                "stratified-onboard-events-v1",
            ):
                from demonstrated_lanes import coverage

                _, plan = coverage(
                    tape,
                    ticks,
                    focused=receipt["sampling"] == "stratified-onboard-events-v1",
                )
                saved = receipt["coverage"]
                complete = (
                    ticks == 5 * receipt["seconds"]
                    and ticks > 0
                    and saved["photos"] == plan["photos"] == receipt["stats"]["photos"]
                    and saved["tickMaskSHA256"] == plan["tickMaskSHA256"]
                    and bool(receipt.get("cameraEvidenceSHA256"))
                )
            elif receipt.get("sampling") == "chronological-onboard-v1":
                blocks, tail = divmod(ticks, 450)
                complete = (
                    ticks == 5 * receipt["seconds"]
                    and ticks > 0
                    and receipt["stats"]["photos"] == 125 * blocks + min(tail, 125)
                    and bool(receipt.get("cameraEvidenceSHA256"))
                )
            else:
                complete = ticks == 3000
            if not receipt["teacherOnly"] or receipt["seed"] != seed or not complete:
                raise ValueError("Incomplete demonstrated section")
            if (
                hashlib.sha256(tape.read_bytes()).hexdigest()
                != receipt["sourceTapeSHA256"]
            ):
                raise ValueError("Different demonstration source")
            for line in (folder / "labels.jsonl").open():
                a = json.loads(line)
                r, y = a["input"], a["target"]
                n = y["label"]
                if r["seed"] != seed or not eligible(r["menu"]) or n not in NAMES:
                    continue
                paths = r["state"]["feasiblePaths"]
                x, z = paths[n]["inThreeSecondsM"]
                fx, fz = y["teacherEndpoint"]
                if abs(fx - x) > 0.65 or abs(fz - z) > max(1.25, 0.14 * fz):
                    continue
                # The realized trajectory is an imitation target. No hypothetical progress is attached to it.
                weight = np.clip(
                    (y["secondErrorM"] - y["endpointErrorM"])
                    / max(1.8, 0.16 * max(fz, 0)),
                    0.25,
                    1.5,
                )
                rows.append(
                    {
                        "input": r,
                        "target": {
                            "label": n,
                            "weight": float(weight),
                            "reason": "observed demonstration",
                        },
                        "audit": a["audit"],
                    }
                )
            if motion_targets:
                occupied = {(z["input"]["seed"], z["input"]["frame"]) for z in rows}
                seen = set()
                for line in (folder / "motion.jsonl").open():
                    z = json.loads(line)
                    r, y = z["input"], z["target"]
                    key = (r["seed"], r["frame"])
                    if (
                        key in seen
                        or r["seed"] != seed
                        or r["frame"] != z["audit"]["sourceFrame"]
                        or not eligible(r["menu"])
                        or y["label"] not in r["menu"]
                        or not 0 < y["weight"] <= 0.8
                        or not 0 <= y["corridorErrorM"] <= 0.55
                        or set(y["offeredMeters"]) != set(r["menu"])
                    ):
                        raise ValueError("Malformed or duplicate onboard motion target")
                    seen.add(key)
                    if key not in occupied:
                        rows.append(z)
                count = sum(
                    receipt["stats"].get("directional " + k, 0)
                    for k in ("above", "below")
                )
                if len(seen) != count:
                    raise ValueError("Motion evidence incomplete")
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {k: sum(1 for _ in (out / f"{k}.jsonl").open()) for k in SPLITS}


def extract(corpus, dataset):
    """Store variable-sized probability vectors as a flat array with explicit offsets."""
    model = None
    result = {}
    for split in SPLITS:
        rows = [json.loads(l) for l in (dataset / f"{split}.jsonl").open()]
        digest = hashlib.sha256(
            (
                REVISION
                + json.dumps(
                    [r["input"] for r in rows], separators=(",", ":"), sort_keys=True
                )
            ).encode()
        ).hexdigest()
        target = dataset / f"{split}-{digest[:16]}.npz"
        if not target.exists():
            inputs = [r["input"] for r in rows]
            matched = load_partial(
                target.with_suffix(".verified-partial.npz"), inputs, digest
            )
            hs = []
            scores = []
            offsets = [0]
            missing = [i for i in range(len(rows)) if i not in matched]
            if missing:
                if model is None:
                    model = frozen_model()
                with capture(model.engine) as slot:
                    for n, i in enumerate(missing):
                        if n % 16 == 0:
                            require_headroom()
                            if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
                                raise MemoryError(
                                    "Native feature extraction exceeded the memory budget"
                                )
                        r = inputs[i]
                        answer = infer(model, corpus, r)
                        matched[i] = (
                            slot["hidden"].copy(),
                            [answer["probabilities"][k] for k in r["menu"]],
                        )
            for i in range(len(rows)):
                h, p = matched[i]
                hs.append(h)
                scores.extend(p)
                offsets.append(len(scores))
            tmp = target.with_suffix(".partial.npz")
            np.savez_compressed(
                tmp,
                h=np.asarray(hs, "f4"),
                p=np.asarray(scores, "f4"),
                offsets=offsets,
                digest=digest,
            )
            tmp.replace(target)
        with np.load(target, allow_pickle=False) as z:
            h, p, ds = z["h"], z["p"], z["offsets"]
            if (
                str(z["digest"]) != digest
                or len(h) != len(rows)
                or len(ds) != len(rows) + 1
            ):
                raise ValueError("Changed cached decisions")
            sub = []
            for i, rr in enumerate(rows):
                r = rr["input"]
                v = p[ds[i] : ds[i + 1]]
                if len(v) != len(r["menu"]):
                    raise ValueError("Wrong number of native choices")
                sub.append(
                    (
                        tuple(r["menu"]),
                        h[i],
                        r["state"],
                        v,
                        rr["target"],
                        (r["seed"], r["section"], r["frame"]),
                    )
                )
            result[split] = sub
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(build(a.corpus, a.out))
