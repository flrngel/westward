"""Assemble an isolated research driver from the merged sources, without changing the default driver."""

import argparse
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "early-lanes": ("shared", "recovery", "early-lanes"),
    "native": ("shared", "native"),
    "recovery": ("shared", "recovery"),
}


def prepare(name, output):
    target = output.resolve()
    if target.is_relative_to(ROOT):
        raise ValueError("Choose a new directory outside the source tree")
    # Only tracked sources belong in an experiment. Never copy credentials, checkpoints or recordings.
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    sources = {
        Path(f): ROOT / f for f in files
        if f and Path(f).parts[0] in {
            "drivers", "training", "scripts", "server", "src", "public", "examples",
            "index.html", "package.json", "package-lock.json",
        }
    }
    for layer in PROFILES[name]:
        folder = ROOT / "research" / layer
        overrides = {
            p.relative_to(folder): p for p in (ROOT / f for f in files)
            if p.is_relative_to(folder) and p.suffix in {".py", ".js", ".mjs"}
        }
        if not overrides or overrides.keys() - sources.keys():
            raise ValueError(f"Missing or unrecognized source for {layer}")
        sources.update(overrides)
    target.mkdir(parents=True)
    for rel, src in sources.items():
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    print(f"Prepared {name} in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.profile, args.output)
