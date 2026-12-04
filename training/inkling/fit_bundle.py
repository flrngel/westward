"""Identify the private fit splits and verify their content before upload."""

import hashlib
import json
from pathlib import Path


def verified_fit(root):
    root = Path(root).expanduser()
    manifest_bytes = (root / "manifest.json").read_bytes()
    files = {
        k: v
        for k, v in json.loads(manifest_bytes)["files"].items()
        if k.startswith("halo/")
    }
    actual = {
        str(p.relative_to(root)) for p in (root / "halo").rglob("*") if p.is_file()
    }
    if not files or set(files) != actual:
        raise ValueError("Upload does not match the prepared fit splits")
    for name, expected in files.items():
        path = root / name
        if not path.resolve().is_relative_to((root / "halo").resolve()):
            raise ValueError("Path outside the fit dataset")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Dataset checksum mismatch: {name}")
    return hashlib.sha256(manifest_bytes).hexdigest()[:20], sorted(files)
