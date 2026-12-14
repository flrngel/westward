"""Capture the frozen D1 answer slot from the exact, previously verified camera image."""

import argparse
import hashlib
import json
import os
import numpy as np
from pathlib import Path
from local_fit import infer, capture
from check_focus import frozen_model
from drivers.local_vision.memory_pressure import (
    require_headroom,
    footprint,
    FOOTPRINT_LIMIT,
)
from drivers.local_vision.drive import REVISION


def extract(corpus, dataset):
    model = None
    out = {}
    for split in ("train", "validation", "test"):
        p = dataset / f"{split}.jsonl"
        rr = [json.loads(l) for l in p.read_text().splitlines() if l]
        inp = [r["input"] for r in rr]
        digest = hashlib.sha256(
            (REVISION + json.dumps(inp, sort_keys=True, separators=(",", ":"))).encode()
        ).hexdigest()
        f = dataset / f"{split}-{digest[:16]}.npz"
        if not f.exists():
            if model is None:
                model = frozen_model()
            hidden = []
            prior = []
            with capture(model.engine) as state:
                for i, r in enumerate(inp):
                    if i % 16 == 0:
                        require_headroom()
                        if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
                            raise RuntimeError(
                                "Native extraction exceeds the local memory limit"
                            )
                    ans = infer(model, corpus, r)
                    hidden.append(state["hidden"].copy())
                    prior.append([ans["probabilities"][k] for k in r["menu"]])
            tmp = f.with_suffix(".partial.npz")
            np.savez_compressed(
                tmp,
                h=np.asarray(hidden, "f4"),
                p=np.asarray(prior, "f4"),
                digest=digest,
            )
            tmp.replace(f)
        z = np.load(f, allow_pickle=False)
        if len(z["h"]) != len(rr) or str(z["digest"]) != digest:
            raise ValueError("Feature cache identity mismatch")
        out[split] = [
            (
                tuple(r["menu"]),
                h,
                r["state"],
                v,
                y["target"],
                (r["seed"], r["section"], r["frame"]),
            )
            for r, h, v, y in zip(inp, z["h"], z["p"], rr, strict=True)
        ]
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("corpus", type=Path)
    a.add_argument("dataset", type=Path)
    args = a.parse_args()
    print({k: len(v) for k, v in extract(args.corpus, args.dataset).items()})
