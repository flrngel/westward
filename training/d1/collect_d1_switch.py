"""Measure the two actual first commands where calibrated D1 votes disagree."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from collect_native_option_clock import run
from sample_native_motion import SOURCES


def sites_for(report):
    rc = json.loads(report.read_text())
    if not rc["passed"]:
        raise ValueError("No qualified candidate")
    sites = defaultdict(dict)
    for q in [rc["selected"]["cv"], *rc["scores"].values()]:
        for k, f, a, b, dt in q["changes"]:
            if k == 61583:
                raise ValueError("Not training traffic")
            if dt is not None:
                continue
            if a == "yield" or a == "creep" and b != "yield":
                pair = (b, a)
            else:
                pair = (a, b)
            if sites[k].setdefault(f, pair) != pair:
                raise ValueError("Different alternatives for one frame")
    return sites


def collect(root, report, out, url):
    collect_pairs(root, sites_for(report), out, url)


def collect_pairs(root, sites, out, url):
    for g in ("test", "validation", "train"):
        for k, src in SOURCES[g].items():
            if not sites.get(k):
                continue
            pairs = sites.pop(k)

            def select(source, seed, batch=pairs):
                return len(batch), {f: m for f, (m, h) in batch.items()}

            run(
                (root / src).with_suffix(".jsonl"),
                out,
                url,
                selector=select,
                terminal_ticks=26,
                exact=True,
                compare_creep={f: h for f, (m, h) in pairs.items()},
            )
    if sites:
        raise ValueError("Missing independent recordings")


def results(report, archive):
    return read_pairs(sites_for(report), archive)


def read_pairs(sites, archive):
    from fit_coasting import arm_valid

    result = {}
    for k, group in sites.items():
        if k == 61583 or not any(k in part for part in SOURCES.values()):
            raise ValueError("Unknown switch traffic")
        d = archive / str(k)
        card = json.loads((d / "complete.json").read_text())
        if not card["complete"] or card["selected"] != len(group) or card["seed"] != k:
            raise ValueError("Missing physical pairs")
        for entry in map(json.loads, (d / "examples.jsonl").open()):
            q, t = entry["input"], entry["target"]
            f = q["frame"]
            move, hold = group.pop(f)
            if q["seed"] != k or q["name"] != move:
                raise ValueError("Wrong move")
            if t.get("excluded"):
                continue
            if not (
                t["repeated"]
                and t["selected"] in ("move", "hold")
                and t["frame"] == f
                and t["terminalTicks"] == 26
                and t["holdTicks"] == 1
                and q["choice"] == (move if t["selected"] == "move" else hold)
            ):
                raise ValueError("Unverified original command")
            h, m = t["hold"], t["move"]
            valid = [bool((a["onward"] or {}).get("frames") and arm_valid(a)) for a in (h, m)]
            diffs = [
                (48.2 if a is None else a) - (48.2 if b is None else b)
                for a, b in zip(h["times"], m["times"], strict=True)
                if a is not None or b is not None
            ]
            delta = round(sum(diffs[-2:]) / min(len(diffs), 2), 3) if diffs and all(valid) else 0.0
            result[k, f] = q, move, hold, (delta, valid)
        if group:
            raise ValueError("Missing switch")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "report", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--url", required=True)
    collect(**vars(p.parse_args()))
