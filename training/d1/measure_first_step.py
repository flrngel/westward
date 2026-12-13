"""Recheck sustained labels with the actual first D1 command on the same observation."""

import argparse
from collections import defaultdict
from pathlib import Path

from compact_activations import inputs


def targets(native, paired):
    out = defaultdict(dict)
    for _, _, q, y in inputs(native, paired):
        if y and q["choice"] in ("yield", q["name"]) and q["name"] != "slow_for_traffic":
            out[q["seed"]][q["frame"]] = (q["name"], "yield")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "native", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--paired", type=Path, nargs="+", required=True)
    p.add_argument("--url", required=True)
    a = p.parse_args()
    from collect_d1_switch import collect_pairs

    collect_pairs(a.root, targets(a.native, a.paired), a.out, a.url)
