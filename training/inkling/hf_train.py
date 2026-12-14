# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.5.0", "pyyaml>=6,<7"]
# ///
"""Validate a private bundle locally or explicitly launch Halo on Hugging Face Jobs."""

import argparse
import json
import re
import uuid
from pathlib import Path

import yaml
from huggingface_hub import HfApi, Volume
from fit_bundle import verified_fit


def prepare(root, namespace, full, launch):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", namespace):
        raise ValueError("Use one Hugging Face user or organization namespace")
    dataset_id, files = verified_fit(root)
    bucket = f"{namespace}/inkling-driving"
    data_prefix = f"datasets/{dataset_id}"
    run = ("epoch" if full else "smoke") + "-" + uuid.uuid4().hex[:12]
    run_prefix = f"runs/{run}"
    recipe = yaml.safe_load(Path(__file__).with_name("sft.yaml").read_text())
    recipe.update(dataset="/input/halo", output_dir="/output/checkpoints")
    if not full:
        recipe.update(
            max_steps=1,
            gradient_accumulation_steps=1,
            eval_strategy="no",
            save_strategy="steps",
            save_steps=1,
            warmup_steps=0,
        )
    job = dict(
        namespace=namespace,
        name=f"inkling-{run}",
        flavor="h200",
        attempts=1,
        timeout="4h" if full else "30m",
        image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        command=[
            "bash",
            "-ec",
            'cd /workspace && halo launch sft /output/recipe.yaml && test -n "$(find /output/checkpoints -name adapter_model.safetensors -print -quit)"',
        ],
        volumes=[
            Volume(
                type="bucket",
                source=bucket,
                path=data_prefix,
                mount_path="/input",
                read_only=True,
            ),
            Volume(
                type="bucket",
                source=bucket,
                path=run_prefix,
                mount_path="/output",
                read_only=False,
            ),
        ],
    )
    result = dict(
        datasetId=dataset_id,
        files=len(files),
        bucket=bucket,
        output=run_prefix,
        gpu=job["flavor"],
        timeout=job["timeout"],
        launched=False,
    )
    if launch:
        api = HfApi(token=True)
        api.create_bucket(bucket, private=True, exist_ok=True)
        if not api.bucket_info(bucket).private:
            raise ValueError("Training materials require a private bucket")
        api.batch_bucket_files(
            bucket,
            add=[(root / name, f"{data_prefix}/{name}") for name in files]
            + [(yaml.safe_dump(recipe).encode(), f"{run_prefix}/recipe.yaml")],
        )
        info = api.run_job(**job)
        result.update(launched=True, jobId=info.id)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument(
        "--namespace", required=True, help="Account that owns the compute credits"
    )
    p.add_argument(
        "--launch",
        action="store_true",
        help="Upload the fit splits and start a billable job",
    )
    p.add_argument(
        "--full",
        action="store_true",
        help="Train beyond the default one-step smoke run",
    )
    a = p.parse_args()
    print(
        json.dumps(
            prepare(a.bundle.expanduser(), a.namespace, a.full, a.launch), indent=2
        )
    )
