"""Prespecified traffic assignments for independent camera demonstrations."""

import json
from pathlib import Path

_REGISTRY = json.loads(
    (Path(__file__).parent / "physical_lanes/demonstration_seeds.json").read_text()
)
SEEDS = frozenset(n for group in _REGISTRY.values() for n in group)
if len(SEEDS) != sum(map(len, _REGISTRY.values())) or 61583 in SEEDS:
    raise ValueError("Demonstration splits overlap or include the scored commute")


def splits(extended=False):
    train = _REGISTRY["train"] + (_REGISTRY["extraTrain"] if extended else [])
    return {
        k: tuple(v)
        for k, v in {
            "train": train,
            "validation": _REGISTRY["validation"],
            "test": _REGISTRY["test"],
        }.items()
    }
