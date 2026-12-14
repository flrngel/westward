"""Select a quantized Halo checkpoint by validation behavior before scoring other splits."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load

from check_focus import check_files
from drivers.local_vision.memory_pressure import require_headroom
from fit_maneuver_head import evaluate


def score(path, data, groups, splits):
    require_headroom()
    mx.clear_cache()
    model = load(str(path))[0]
    records = {s: evaluate(model, data / s, groups[s]) for s in splits}
    for s, values in records.items():
        print(path.name, s, {k: v for k, v in values.items() if k != 'changes'}, flush=True)
    return records


def rank(item):
    result = item["validation"]
    return result["retained"], result["corrected"], -result["candidateNLL"]


def select(data, paths, output):
    if output.exists() or paths[0].resolve() == paths[1].resolve():
        raise ValueError("Provide two distinct checkpoints and a new report path")
    mx.set_memory_limit(4 * 1024**3)
    mx.set_cache_limit(96 * 1024**2)
    groups, _ = check_files(data)
    results = {}
    for name, path in zip(("midpoint", "final"), paths, strict=True):
        item = score(path, data, groups, ["validation"])
        stamps = hashlib.sha256()
        for weight in sorted(path.glob('*.safetensors')):
            with weight.open('rb') as stream:
                stamps.update(hashlib.file_digest(stream, 'sha256').digest())
        results[name] = dict(**item, recorderRevision=stamps.hexdigest())
    chosen = max(results, key=lambda key: rank(results[key]))
    report = dict(selection="Maximize retained validation choices, then corrected choices, then minimize validation NLL.",
                  chosen=chosen, candidates=results)
    print("Selection locked", chosen, flush=True)
    for item, path in zip(results.values(), paths, strict=True):
        item.update(score(path, data, groups, ["test", "train"]))
    with output.open('x') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "midpoint", "final", "report"):
        parser.add_argument(name, type=Path)
    options = parser.parse_args()
    select(options.dataset, [options.midpoint, options.final], options.report)
