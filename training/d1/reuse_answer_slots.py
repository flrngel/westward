"""Reuse exact frozen D1 activations across overlapping local camera schedules."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from drivers.local_vision.drive import REVISION


def read(path):
    return [json.loads(l)["input"] for l in path.open()]


def identity(rows):
    return hashlib.sha256(
        (REVISION + json.dumps(rows, sort_keys=True, separators=(",", ":"))).encode()
    ).hexdigest()


def signature(row):
    # Keep ordering of the structured prompt and answer names. A label, route
    # station or split is never a substitute for the actual model input.
    encoded = json.dumps(
        [REVISION, row["pixels"], row["state"], row["query"], row["menu"]],
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def pack(path, rows, positions, values):
    ps = [values[i][1] for i in positions]
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        name = f.name
    try:
        np.savez_compressed(
            name,
            indices=positions,
            signatures=[signature(rows[i]) for i in positions],
            h=np.stack([values[i][0] for i in positions]),
            p=np.concatenate(ps),
            offsets=np.cumsum([0, *map(len, ps)]),
            digest=identity(rows),
        )
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def load_partial(path, rows, digest):
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as z:
        ids = z["indices"].tolist()
        if (
            str(z["digest"]) != digest
            or ids != sorted(set(ids))
            or any(not 0 <= i < len(rows) for i in ids)
        ):
            raise ValueError("Wrong partial D1 activation schedule")
        h, p, off = z["h"], z["p"], z["offsets"]
        if (
            z["signatures"].tolist() != [signature(rows[i]) for i in ids]
            or len(h) != len(ids)
            or off.tolist()
            != np.cumsum([0, *(len(rows[i]["menu"]) for i in ids)]).tolist()
            or len(p) != off[-1]
        ):
            raise ValueError("Wrong D1 activation input or output shape")
        return {i: (h[j], p[off[j] : off[j + 1]]) for j, i in enumerate(ids)}


def prepare(corpus, dataset, sources):
    result = {}
    for split in ("train", "validation", "test"):
        rows = read(dataset / (split + ".jsonl"))
        if any(r["seed"] == 61583 for r in rows):
            raise ValueError("No scored exposures in training or calibration")
        digest = identity(rows)
        wanted = {signature(r) for r in rows}
        found = {}
        # Source and destination must use the same split. Bind every imported
        # activation to the complete original ordered set and its pinned revision.
        for root in sources:
            f = root / (split + ".jsonl")
            if not f.is_file():
                continue
            src = read(f)
            d = identity(src)
            archive = root / (split + "-" + d[:16] + ".npz")
            if not archive.exists():
                continue
            with np.load(archive, allow_pickle=False) as z:
                if "offsets" not in z or str(z["digest"]) != d:
                    raise ValueError(
                        "Source is not a frozen demonstration activation cache"
                    )
                h, p, off = z["h"], z["p"], z["offsets"]
                if (
                    len(h) != len(src)
                    or off.tolist()
                    != np.cumsum([0, *(len(r["menu"]) for r in src)]).tolist()
                    or len(p) != off[-1]
                ):
                    raise ValueError("Source activations have the wrong shape")
                for j, r in enumerate(src):
                    k = signature(r)
                    if k not in wanted:
                        continue
                    if r["seed"] == 61583:
                        raise ValueError("Scored source input")
                    v = (h[j].copy(), p[off[j] : off[j + 1]].copy())
                    if k in found and any(
                        not np.array_equal(a, b)
                        for a, b in zip(v, found[k], strict=True)
                    ):
                        raise ValueError(
                            "Two caches disagree on the same frozen D1 observation"
                        )
                    found[k] = v
        values = {}
        for i, r in enumerate(rows):
            k = signature(r)
            if k not in found:
                continue
            with Image.open(corpus / r["image"]) as im:
                if (
                    hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                    != r["pixels"]
                ):
                    raise ValueError("Destination photograph changed")
            values[i] = found[k]
        if values:
            kind = "" if len(values) == len(rows) else ".verified-partial"
            path = dataset / (split + "-" + digest[:16] + kind + ".npz")
            if path.exists() and not kind:
                with np.load(path, allow_pickle=False) as z:
                    if str(z["digest"]) != digest or any(
                        not np.array_equal(z["h"][i], v[0])
                        or not np.array_equal(
                            z["p"][z["offsets"][i] : z["offsets"][i + 1]], v[1]
                        )
                        for i, v in values.items()
                    ):
                        raise ValueError("Existing full cache disagrees")
            else:
                pack(path, rows, sorted(values), values)
                loaded = load_partial(path, rows, digest)
                if any(
                    not np.array_equal(a, b)
                    for i in values
                    for a, b in zip(loaded[i], values[i], strict=True)
                ):
                    raise ValueError("Repacked activation changed on reload")
        result[split] = {"matched": len(values), "rows": len(rows)}
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "dataset"):
        a.add_argument(k, type=Path)
    a.add_argument("sources", type=Path, nargs="+")
    print(json.dumps(prepare(**vars(a.parse_args()))))
