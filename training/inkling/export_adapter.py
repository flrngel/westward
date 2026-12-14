"""Convert an Inkling Mini attention LoRA for the pinned llama.cpp local driver."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from safetensors.torch import load_file, save_file


def export(checkpoint, base_config, llama_cpp, output):
    config = json.loads((checkpoint / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA":
        raise ValueError("Expected a PEFT LoRA checkpoint")
    if output.exists():
        raise FileExistsError(output)
    weights = load_file(checkpoint / "adapter_model.safetensors")
    aliases = {
        name.replace(
            ".self_attn.relative_position_bias.linear.", ".self_attn.r_proj.linear."
        ): tensor
        for name, tensor in weights.items()
    }
    if len(aliases) != len(weights) or not any(
        ".self_attn.r_proj.linear." in k for k in aliases
    ):
        raise ValueError("Expected an Inkling relative-position attention adapter")
    if not all(t.isfinite().all().item() for t in aliases.values()):
        raise ValueError("Checkpoint contains non-finite weights")
    if not any(t.count_nonzero().item() for k, t in aliases.items() if ".lora_B." in k):
        raise ValueError("The adapter has no learned output weights")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        shutil.copyfile(
            checkpoint / "adapter_config.json", stage / "adapter_config.json"
        )
        save_file(aliases, stage / "adapter_model.safetensors")
        gguf = stage / "local.gguf"
        subprocess.run(
            [
                sys.executable,
                str(llama_cpp / "convert_lora_to_gguf.py"),
                "--base",
                str(base_config),
                "--outtype",
                "f16",
                "--outfile",
                str(gguf),
                str(stage),
            ],
            check=True,
        )
        with gguf.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("Invalid converter output")
        gguf.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "base_config", "llama_cpp", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    export(a.checkpoint, a.base_config, a.llama_cpp, a.output)
