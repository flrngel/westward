"""Recheck sustained labels with the actual first D1 command on the same observation."""

import argparse
from collections import defaultdict
from pathlib import Path

from compact_activations import inputs


def targets(native, paired, missing_slow=None):
    out = defaultdict(dict)
    for _, folder, q, y in inputs(native, paired, missing_slow):
        if missing_slow is not None:
            # add_exact only replaces a site after verifying the recorded
            # first command. Exclusions and unsampled sites keep their old
            # folder and still need a real single-command trial.
            if q["name"] != "slow_for_traffic" or folder == missing_slow / str(q["seed"]):
                continue
        elif q["name"] == "slow_for_traffic":
            continue
        if y and q["choice"] in ("yield", q["name"]):
            out[q["seed"]][q["frame"]] = (q["name"], "yield")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "native", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--paired", type=Path, nargs="+", required=True)
    p.add_argument("--url", required=True)
    p.add_argument(
        "--missing-slow", type=Path, help="Measure slow approaches missing from this exact archive"
    )
    a = p.parse_args()
    from collect_d1_switch import collect_pairs

    collect_pairs(a.root, targets(a.native, a.paired, a.missing_slow), a.out, a.url)
