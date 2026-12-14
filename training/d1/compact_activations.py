"""Cache native answer slots for a losslessly packed camera scene, independent of its labels."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from check_focus import frozen_model
from fit_native_option_clock import SPLITS, label
from local_fit import capture
from PIL import Image
from sample_native_motion import SOURCES

from drivers.local_vision.compact_d1 import action, prompt, unpack
from drivers.local_vision.drive import MODEL, REVISION
from drivers.local_vision.memory_pressure import (
    FOOTPRINT_LIMIT,
    footprint,
    require_headroom,
)


def one_step(target):
    """Exact 200 ms command reward, with no positive time credit from missing continuations."""
    from fit_coasting import arm_valid

    if target.get("excluded"):
        return
    if (
        target.get("holdTicks") != 1
        or not target.get("repeated")
        or target.get("terminalTicks") != 26
        or target.get("selected") not in ("move", "hold")
    ):
        raise ValueError("Expected a repeated one-step decision")
    hold, move = target["hold"], target["move"]
    valid = [arm_valid(a) for a in (hold, move)]
    if not all(valid):
        return 0.0, valid
    dt = [
        (48.2 if h is None else h) - (48.2 if m is None else m)
        for h, m in zip(hold["times"], move["times"], strict=True)
        if h is not None or m is not None
    ]
    return (float(np.mean(dt[-2:])) if dt else 0.0), valid


def add_exact(data, root):
    from exact_motion_sites import SPLIT

    cases = {(q["seed"], q["frame"]): (split, d, q, y) for split, d, q, y in data}
    if len(cases) != len(data):
        raise ValueError("Duplicate native site")
    seeds = {q["seed"]: split for split, _, q, _ in data}
    pictures = {q["pixels"]: split for split, _, q, _ in data}
    # Preserve the original compact readout's split, even when the separate
    # braking study had used a different development set. Never move a held
    # seed into training. Skip the conflicting auxiliary batch entirely.
    for role, group in SPLIT.items():
        for seed in group:
            split = seeds.setdefault(seed, role)
            if seed == 363017 and role == "validation" and split == "train":
                continue
            if seed == 61583 or (role == "train") != (split == "train"):
                raise ValueError("Non-independent exact source")
            folder = root / str(seed)
            rc = json.loads((folder / "complete.json").read_text())
            seen = set()
            with (folder / "examples.jsonl").open() as f:
                for line in f:
                    row = json.loads(line)
                    q = row["input"]
                    t = row["target"]
                    s = q["state"]
                    fr = q["frame"]
                    if (
                        seed != q["seed"]
                        or fr in seen
                        or pictures.setdefault(q["pixels"], split) != split
                        or q["name"] != action(s)
                        or unpack(json.loads(prompt(s))) != s
                        or q["choice"] != max(q["prior"], key=q["prior"].get)
                        or set(q["prior"]) != set(s["feasiblePaths"])
                    ):
                        raise ValueError("Broken exact camera evidence")
                    seen.add(fr)
                    new = one_step(t)
                    if new is None:
                        continue
                    if t["frame"] != fr or (q["choice"] == "yield") != (t["selected"] == "hold"):
                        raise ValueError("Wrong first control")
                    site = seed, fr
                    if site in cases:
                        _, _, old, y = cases[site]
                        if key(q) != key(old) or q["prior"] != old["prior"]:
                            raise ValueError("Different D1 input")
                        if y is not None:
                            valid = [a and b for a, b in zip(y[1], new[1], strict=True)]
                            new = (new[0] if all(valid) else 0.0), valid
                    cases[site] = split, folder, q, new
            if not rc["complete"] or rc["seed"] != seed or len(seen) != rc["selected"]:
                raise ValueError("Truncated site list")
    return list(cases.values())


def inputs(native, paired, exact=None):
    used = {}
    pictures = {}
    result = []
    for split, group in SOURCES.items():
        for seed in group:
            if seed in used or seed == 61583:
                raise ValueError("Traffic leakage")
            used[seed] = split
            root = native / split / str(seed)
            cases = {}
            paired_frames = set()
            with (root / "decisions.jsonl").open() as f:
                for line in f:
                    q = json.loads(line)
                    cases[q["frame"]] = (root, q, None)
            if seed in SPLITS[split]:
                for old in paired:
                    d = old / str(seed)
                    receipt = json.loads((d / "complete.json").read_text())
                    if not receipt["complete"] or receipt["seed"] != seed:
                        raise ValueError("Wrong physical arm")
                    with (d / "examples.jsonl").open() as f:
                        count = 0
                        for line in f:
                            count += 1
                            row = json.loads(line)
                            q = row["input"]
                            fr = q["frame"]
                            truth = label(row["target"])
                            if truth is None or action(q["state"]) != q["name"]:
                                continue
                            if fr in paired_frames or q["seed"] != seed:
                                raise ValueError("Repeated physical site")
                            if fr in cases and cases[fr][1]["pixels"] != q["pixels"]:
                                raise ValueError("Replaced exposure")
                            paired_frames.add(fr)
                            cases[fr] = d, q, truth
                        if count != receipt["selected"]:
                            raise ValueError("Truncated physical arms")
            for d, q, truth in cases.values():
                state = q["state"]
                if (
                    q["seed"] != seed
                    or action(state) != q["name"]
                    or unpack(json.loads(prompt(state))) != state
                    or q["pixels"] in pictures
                    and pictures[q["pixels"]] != split
                    or q["choice"] != max(q["prior"], key=q["prior"].get)
                    or set(q["prior"]) != set(state["feasiblePaths"])
                ):
                    raise ValueError("Broken D1 evidence")
                pictures[q["pixels"]] = split
                result.append((split, d, q, truth))
    return add_exact(result, exact) if exact else result


def key(q, brief=False):
    from drivers.local_vision.road_brief import brief as summarize
    serialized = json.dumps(
        [MODEL, REVISION, q["pixels"], summarize(q["state"]) if brief else prompt(q["state"]), q["query"]], ensure_ascii=False
    )
    return hashlib.sha256(serialized.encode()).hexdigest()


def generate(native, paired, out, exact=None, brief=False):
    from drivers.local_vision.road_brief import brief as summarize
    data = inputs(native, paired, exact)
    out.mkdir(exist_ok=True, parents=True)
    model = None
    totals = []
    for i, (split, d, q, _) in enumerate(data):
        dest = out / (key(q, brief) + ".npz")
        if dest.exists():
            continue
        if i % 12 == 0:
            require_headroom()
            if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
                raise SystemExit("Local D1 memory cap")
        if model is None:
            model = frozen_model()
        with Image.open(d / q["image"]) as raw:
            image = raw.convert("RGB")
        if hashlib.sha256(image.tobytes()).hexdigest() != q["pixels"]:
            raise ValueError("Different camera image")
        s = q["state"]
        start = time.perf_counter()
        with capture(model.engine) as slot:
            r = model.system_one(summarize(s) if brief else prompt(s), q["query"], media=[image])
        elapsed = time.perf_counter() - start
        p = r["answers"]["maneuver"]["probabilities"]
        probs = np.asarray([p[k] for k in s["feasiblePaths"]], dtype=float)
        count = r["usage"]["input_tokens"]
        full_t = full_n = 0.0
        if i % 15 == 1:
            start = time.perf_counter()
            original = model.system_one(s, q["query"], media=[image])
            full_t = time.perf_counter() - start
            full_n = original["usage"]["input_tokens"]
        temp = dest.with_suffix(".part.npz")
        np.savez(
            temp, h=slot["hidden"].astype("f4"), p=probs, n=count, t=elapsed, full_t=full_t, full_n=full_n
        )
        temp.replace(dest)
        if full_t:
            totals.append([elapsed, full_t, count, full_n])
        if i % 50 == 1:
            print(i, len(data), split, np.round(np.mean(totals, axis=0), 3).tolist(), flush=True)
    print("Complete", len(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--paired", type=Path, nargs="*", default=[])
    p.add_argument("--exact", type=Path)
    p.add_argument("--brief", action="store_true")
    generate(**vars(p.parse_args()))
