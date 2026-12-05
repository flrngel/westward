"""Quantize one tensor at a time into the released D1 MLX 4-bit layout."""

import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.lfm3_vl.lfm3_vl import Model
from safetensors import safe_open
from huggingface_hub import snapshot_download

TEMPLATE = "LiquidAI/d1-2B-MLX-4bit"
REVISION = "afeb4a3141bf4040cbc312d0ccc14eac719024c5"


def convert(source, out):
    template = Path(
        snapshot_download(
            TEMPLATE,
            revision=REVISION,
            allow_patterns=["*.safetensors", "*.json", "*.jinja"],
            local_files_only=True,
        )
    )
    cfg = json.loads((template / "config.json").read_text())
    view = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(tie_word_embeddings=cfg["text_config"]["tie_word_embeddings"])
        )
    )
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    mx.set_memory_limit(3 * 1024**3)
    mx.set_cache_limit(64 * 1024**2)
    with safe_open(template / "model.safetensors", framework="numpy") as f:
        layout = {k: (f.get_slice(k).get_shape(), f.get_slice(k).get_dtype()) for k in f.keys()}
    types = {"U32": mx.uint32, "F16": mx.float16}
    index = {}
    shard = {}
    size = 0

    def flush():
        nonlocal size
        if not shard:
            return
        name = f"weights-{len(set(index.values())) + 1:04}.safetensors"
        mx.save_safetensors(str(out / name), shard, metadata={"format": "mlx"})
        for k in shard:
            index[k] = name
        shard.clear()
        size = 0
        mx.clear_cache()

    for path in sorted(source.glob("*.safetensors")):
        with safe_open(path, framework="mlx") as weights:
            for key in weights.keys():
                for name, value in Model.sanitize(view, {key: weights.get_tensor(key)}).items():
                    prefix = name.removesuffix(".weight")
                    if name.endswith(".weight") and prefix + ".scales" in layout:
                        w, s, b = mx.quantize(value.astype(mx.float16), group_size=64, bits=4, mode="affine")
                        tensors = {name: w, prefix + ".scales": s, prefix + ".biases": b}
                    else:
                        tensors = {name: value.astype(types[layout[name][1]])}
                    for k, v in tensors.items():
                        if (
                            k in index
                            or k in shard
                            or list(v.shape) != layout[k][0]
                            or v.dtype != types[layout[k][1]]
                        ):
                            raise ValueError(k)
                        mx.eval(v)
                        shard[k] = v
                        size += v.nbytes
                    if size >= 110 * 1024**2:
                        flush()
    flush()
    if index.keys() != layout.keys():
        raise ValueError(f"Missing tensors: {layout.keys() - index.keys()}")
    for p in template.iterdir():
        if p.suffix in (".json", ".jinja") and p.name != "model.safetensors.index.json":
            shutil.copyfile(p, out / p.name)
    for name in ("LICENSE", "westward-input.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, out / name)
    (out / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(p.stat().st_size for p in out.glob("*.safetensors"))},
                "weight_map": index,
            },
            indent=2,
        )
    )
    print(f"Exported {len(index)} arrays in {len(set(index.values()))} shards")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    convert(a.source, a.out)
