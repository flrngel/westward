"""Extend a clean camera-browser prefix using offline search in exactly that simulator."""

import argparse
import json
from pathlib import Path

from capture_demonstration_bus import BLOCK
from demonstration_seeds import SEEDS
from playwright.sync_api import sync_playwright


def run(url, source, output, seed, seconds, limit, preview_seconds=0):
    if seed not in SEEDS or not 0 <= seconds < limit <= 3000:
        raise ValueError("Unregistered source or invalid continuation")
    cc = [json.loads(l) for l in source.read_text().splitlines()][: seconds * 5]
    if len(cc) != seconds * 5:
        raise ValueError("Prefix shorter than requested")
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = br.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/repair",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/repair")
            pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});return rec.resetTrial({seed,station:0})}""",
                seed,
            )
            for i in range(0, len(cc), 90):
                rr = pg.evaluate(BLOCK, cc[i : i + 90])
                if any(
                    any(r["after"][3:]) or r["after"][0] != r["frame"] + 12 for r in rr
                ):
                    raise ValueError("Unsafe or truncated demonstration prefix")
            pg.evaluate(
                "async v=>{window.search=await rec.createDemonstrationSearch(...v)}",
                [seed, preview_seconds],
            )
            last = None
            while last is None or not last["done"] and last["seconds"] < limit:
                last = pg.evaluate("search.advance()")
                if last["cycles"] % 5 == 0 or last["done"]:
                    print(seed, last, flush=True)
            result = pg.evaluate("search.result()")
            tape = cc + result.pop("controls")
            if any(row[0] != 12 * i for i, row in enumerate(tape)):
                raise ValueError("Unaligned output tape")
            (output / f"{seed}-controls.jsonl").write_text(
                "".join(json.dumps(c) + "\n" for c in tape)
            )
            (output / f"{seed}-search.json").write_text(
                json.dumps(
                    {
                        **last,
                        **result,
                        "seed": seed,
                        "prefixSeconds": seconds,
                        "queuePreviewSeconds": preview_seconds,
                        "authority": "privileged browser search; separate replay required",
                    },
                    indent=2,
                )
            )
        finally:
            br.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--url", required=True)
    for n in ("seed", "seconds", "limit"):
        p.add_argument("--" + n, type=int, required=True)
    p.add_argument("--preview-seconds", type=int, choices=(0, 24, 36), default=0)
    run(**vars(p.parse_args()))
