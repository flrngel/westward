"""Run smoke, reload and full post-training on the competition's Halo H100 image."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REVISION = "8d1a2371d74692795ed438fef5c425f2978c80f0"
VOLUME = modal.Volume.from_name("self-drive-halo", create_if_missing=False)
image = (
    (
        modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
        .entrypoint([])
        .add_local_dir(
            Path(os.environ["HALO_CHECKOUT"]) / "halo", "/opt/contest/halo", ignore=["**/__pycache__/**"]
        )
        .add_local_file(HERE / "fit.py", "/opt/contest/fit.py")
    )
    if modal.is_local()
    else None
)
app = modal.App("westward-d1-road-post-training", image=image)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@app.function(
    gpu="H100", volumes={"/vol": VOLUME}, max_containers=1, timeout=1800, retries=0, scaledown_window=2
)
def fit(run, archive_sha):
    VOLUME.reload()
    root = Path("/vol/d1") / run
    base = Path("/vol/d1/upstream") / REVISION
    if (
        digest(base / "model.safetensors")
        != "b5e573687315e82ea80f4f7dd8d76b5cec3b6ee97e3509fd0493cfebb203719f"
    ):
        raise ValueError("Upstream D1 weight identity mismatch")
    if digest(root / "train.zip") != archive_sha:
        raise ValueError("Training archive identity mismatch")
    env = dict(os.environ, PYTHONPATH="/opt/contest", TOKENIZERS_PARALLELISM="false", WANDB_DISABLED="true")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with zipfile.ZipFile(root / "train.zip") as archive:
            archive.extractall(work / "data")
        for mode in ("smoke", "full"):
            dest = root / mode
            if (dest / "receipt.json").is_file():
                continue
            stage = work / mode
            subprocess.run(
                [
                    sys.executable,
                    "/opt/contest/fit.py",
                    str(base),
                    str(work / "data"),
                    str(stage),
                    *(["--smoke"] if mode == "smoke" else []),
                ],
                env=env,
                check=True,
            )
            proof = json.loads((stage / "receipt.json").read_text())
            if mode == "full":
                proof["weightsSHA256"] = {
                    str(path.relative_to(stage)): digest(path)
                    for folder in ("midpoint", "checkpoint")
                    for path in sorted((stage / folder).glob("*.safetensors"))
                }
                (stage / "receipt.json").write_text(json.dumps(proof, indent=2) + "\n")
            print(mode, json.dumps(proof), flush=True)
            import shutil

            # Commit only complete stages. A smoke receipt unlocks the full run.
            staging = root / (mode + "-uploading")
            shutil.copytree(
                stage,
                staging,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("checkpoint") if mode == "smoke" else None,
            )
            staging.rename(dest)
            VOLUME.commit()
            shutil.rmtree(stage)
    return str(dest)


@app.local_entrypoint()
def main(train: str):
    source = Path(train)
    with tempfile.TemporaryDirectory() as folder:
        packed = Path(folder) / "train.zip"
        with zipfile.ZipFile(packed, "w") as z:
            # Only the supervised rows and referenced camera images leave the machine.
            rows = source / "rows.jsonl"
            z.write(rows, "rows.jsonl")
            images = {json.loads(line)["image"] for line in rows.read_text().splitlines()}
            for name in sorted(images):
                path = (source / name).resolve()
                if not path.is_relative_to(source.resolve()) or not path.is_file():
                    raise ValueError(f"Invalid training image: {name}")
                z.write(path, path.relative_to(source.resolve()))
        sha = digest(packed)
        run = "native-road-" + sha[:12] + "-" + digest(HERE / "fit.py")[:12]
        print("Training volume path:", "/d1/" + run, flush=True)
        with VOLUME.batch_upload(force=True) as upload:
            upload.put_file(packed, f"/d1/{run}/train.zip")
        print(fit.remote(run, sha))
