"""Match genuine teacher photos and frozen D1 activations to 0.6–12 seconds of future instrument readings."""

import hashlib, json
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from reuse_answer_slots import identity, signature
from demonstration_seeds import splits
from teacher_queue_returns import sha


def collect(teachers, sources, out):
    out.mkdir(exist_ok=True, parents=True)
    registry = {}
    buses = {}
    sp = splits(True)
    for d in teachers:
        for split, seeds in sp.items():
            for seed in seeds:
                sub = d / f"camera-{seed}"
                tape = d / f"{seed}-source.jsonl"
                if not (d / f"{seed}-browser-receipt.json").is_file():
                    continue
                card = json.loads((d / f"{seed}-browser-receipt.json").read_text())
                if (
                    not card["reachedGoal"]
                    or card["incident"]
                    or sha(tape) != card["sourceTapeSHA256"]
                ):
                    raise ValueError("Changed source demonstration")
                if seed not in buses:
                    frames = [json.loads(l) for l in tape.open()]
                    if any(q["frame"] != j * 12 for j, q in enumerate(frames)):
                        raise ValueError("Truncated wheel history")
                    buses[seed] = (
                        card["sourceTapeSHA256"],
                        [q["bus"][-1]["wheelSpeedMps"] for q in frames],
                        [q["odo"] for q in frames],
                        [q["command"] for q in frames],
                    )
                elif buses[seed][0] != card["sourceTapeSHA256"]:
                    raise ValueError("Different teacher drive")
                for k in ("duration", "motion", "labels"):
                    f = sub / (k + ".jsonl")
                    if not f.exists():
                        continue
                    for l in f.open():
                        z = json.loads(l)
                        i = z["input"]
                        fr = i["frame"]
                        if (
                            i["seed"] != seed
                            or z["audit"].get("sourceFrame", fr) != fr
                            or fr % 12
                        ):
                            raise ValueError("Teacher exposure mismatch")
                        j = fr // 12
                        _, v, odo, cmd = buses[seed]
                        if j + 60 >= len(v):
                            continue
                        if abs(i["state"]["vehicle"]["wheelSpeedMps"] - v[j]) > 0.002:
                            raise ValueError("Different camera/wheel samples")
                        key = (split, seed, fr, signature(i))
                        if key not in registry:
                            f0 = Path(i["image"])
                            file = (d / f0) if (d / f0).is_file() else sub / f0.name
                            registry[key] = dict(
                                i=i,
                                photo=file,
                                ys=[
                                    v[j + 3],
                                    v[j + 5],
                                    odo[j + 5] - odo[j],
                                    odo[j + 15] - odo[j],
                                    (odo[j + 40] - odo[j + 15]) / 5,
                                    (odo[j + 60] - odo[j + 40]) / 4,
                                ],
                                cmd=cmd[j],
                                verified=pairs(z, k),
                                reason=k,
                            )
                        elif k == "duration":
                            registry[key]["verified"] = pairs(z, k)
    counts = Counter()
    by = {k: [] for k in sp}
    seen = set()
    for src in sources:
        for split in sp:
            f = src / (split + ".jsonl")
            if not f.exists():
                continue
            rr = [json.loads(l)["input"] for l in f.open()]
            digest = identity(rr)
            path = src / f"{split}-{digest[:16]}.npz"
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as q:
                if q["digest"].item() != digest:
                    raise ValueError("Invalid native activation order")
                h, p, ofs = q["h"], q["p"], q["offsets"]
                for j, i in enumerate(rr):
                    key = (split, i["seed"], i["frame"], signature(i))
                    if key not in registry or key in seen:
                        continue
                    seen.add(key)
                    z = registry[key]
                    im = z["photo"]
                    with Image.open(im) as photo:
                        if (
                            hashlib.sha256(photo.convert("RGB").tobytes()).hexdigest()
                            != i["pixels"]
                        ):
                            raise ValueError("Different model image")
                    probs = p[ofs[j] : ofs[j + 1]]
                    by[split].append(
                        (
                            dict(
                                seed=i["seed"],
                                frame=i["frame"],
                                state=i["state"],
                                menu=i["menu"],
                                pixels=i["pixels"],
                                future=z["ys"],
                                command=z["cmd"],
                                verified=z["verified"],
                                source=z["reason"],
                                signature=key[-1],
                            ),
                            h[j].copy(),
                            probs.copy(),
                        )
                    )
                    counts[key[0]] += 1
    for k, rs in by.items():
        (out / f"{k}.jsonl").write_text(
            "".join(json.dumps(r[0], separators=(",", ":")) + "\n" for r in rs)
        )
        if rs:
            np.savez_compressed(
                out / f"{k}.npz",
                h=np.stack([r[1] for r in rs]),
                p=np.concatenate([r[2] for r in rs]),
                offsets=np.cumsum([0, *[len(r[2]) for r in rs]]),
            )
    rep = dict(
        eligible=dict(Counter(k[0] for k in registry)),
        matched=dict(counts),
        seeds=sp,
        columns=[
            "wheel speed at 0.6 s",
            "wheel speed at 1 s",
            "travel through 1 s",
            "travel through 3 s",
            "mean speed from 3 to 8 s",
            "mean speed from 8 to 12 s",
        ],
    )
    (out / "receipt.json").write_text(json.dumps(rep, indent=2))
    print(rep, flush=True)


def pairs(z, k):
    t = z["target"]
    if k == "duration":
        return t.get("pairs", [])
    return (
        [[t["label"], n] for n in z["input"]["menu"] if n != t["label"]]
        if t.get("label")
        else []
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--teachers", nargs="+", type=Path, required=True)
    p.add_argument("--sources", nargs="+", type=Path, required=True)
    collect(**vars(p.parse_args()))
