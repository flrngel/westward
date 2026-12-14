"""Launch one explicitly requested Halo training job on a private Modal volume."""

import os
from pathlib import Path
import subprocess
import uuid

import modal

volume = modal.Volume.from_name("self-drive-halo", create_if_missing=True)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .add_local_file(Path(__file__).with_name("sft.yaml"), "/opt/driving-sft.yaml")
)
app = modal.App("self-drive-inkling", image=image)


@app.function(
    gpu="H200", volumes={"/vol": volume}, timeout=4 * 3600, retries=0, max_containers=1
)
def train(dataset_id: str, run_id: str, full: bool):
    import yaml

    recipe = yaml.safe_load(Path("/opt/driving-sft.yaml").read_text())
    output = Path("/vol/runs") / run_id
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    recipe.update(dataset=f"/vol/datasets/{dataset_id}/halo", output_dir=str(output / "checkpoints"))
    if not full:
        recipe.update(
            max_steps=1,
            gradient_accumulation_steps=1,
            eval_strategy="no",
            save_strategy="steps",
            save_steps=1,
            warmup_steps=0,
        )
    config = output / "recipe.yaml"
    config.write_text(yaml.safe_dump(recipe))
    env = {
        **os.environ,
        "HF_HOME": "/vol/hf",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    try:
        subprocess.run(
            ["halo", "launch", "sft", str(config)],
            check=True,
            cwd="/workspace",
            env=env,
            timeout=4 * 3600 - 120 if full else 25 * 60,
        )
        if not any(output.rglob("adapter_model.safetensors")):
            raise RuntimeError("Training returned without a LoRA checkpoint")
    finally:
        volume.commit()
    return str(output)


@app.local_entrypoint()
def launch(bundle: str, full: bool = False):
    root = Path(bundle).expanduser()
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fit_bundle import verified_fit

    dataset_id, files = verified_fit(root)
    with volume.batch_upload(force=True) as upload:
        for name in sorted(files):
            upload.put_file(root / name, f"/datasets/{dataset_id}/{name}")
    kind = "epoch" if full else "smoke"
    print(train.remote(dataset_id, f"{kind}-{dataset_id}-{uuid.uuid4().hex[:8]}", full))
