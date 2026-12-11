"""Evaluate a training-only traffic search against the actual incumbent teacher tape."""

import argparse, json
from pathlib import Path
from playwright.sync_api import sync_playwright
from demonstration_seeds import splits
from capture_demonstration_bus import BLOCK
from teacher_queue_returns import sha


def run(root, out, url, seed, prefix, check, minimum_gain, queue_options=False, second_merge=False):
    if queue_options and second_merge:raise ValueError("Select one instructor variant")
    if seed not in splits(True)["train"] or not 0 <= prefix < check < 1800:
        raise ValueError("Training seed and increasing clocks required")
    source = root / f"{seed}-source.jsonl"
    card = json.loads((root / f"{seed}-browser-receipt.json").read_text())
    if (
        not card["reachedGoal"]
        or card["incident"]
        or card["sourceTapeSHA256"] != sha(source)
    ):
        raise ValueError("Incomplete clean incumbent")
    with source.open() as f:
        rows = [
            (q["frame"], q["command"], q["odo"], q["remaining"])
            for l in f
            if (q := json.loads(l))
        ]
    if any(fr != i * 12 for i, (fr, *_) in enumerate(rows)):
        raise ValueError("Non-contiguous teacher control")
    out.mkdir(exist_ok=True, parents=True)
    cc = [[fr, cmd] for fr, cmd, _, _ in rows[: prefix * 5]]
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = b.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/lookahead-study",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/lookahead-study")
            pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});return rec.resetTrial({seed,station:0});}""",
                seed,
            )
            for i in range(0, len(cc), 90):
                reports = pg.evaluate(BLOCK, cc[i : i + 90])
                for z in reports:
                    k = z["frame"] // 12
                    if (
                        any(z["after"][3:])
                        or z["after"][0] != 12 * (k + 1)
                        or abs(z["after"][1] - rows[k + 1][2]) > 1e-6
                    ):
                        raise ValueError("Prefix did not reproduce actual teacher")
            pg.evaluate(
                "async ([s,opts])=>{window.search=await rec.createDemonstrationSearch(s,opts)}",
                [seed, "secondMerge" if second_merge else "queueOptions" if queue_options else True],
            )
            gate = None
            while True:
                report = pg.evaluate("search.advance()")
                if report["cycles"] % 4 == 0 or report["done"]:
                    print(seed, report["seconds"], report["station"], flush=True)
                if report["seconds"] >= check and gate is None:
                    k = round(report["seconds"] * 5)
                    if k >= len(rows):
                        raise ValueError("No corresponding original frame")
                    metric = pg.evaluate("search.measureWinner()")
                    if metric["frame"] != 12 * k:
                        raise ValueError("Wrong candidate witness clock")
                    # Replay the original pedals to the identical frame. Neither the path
                    # taken by another beam nor a distance interpolated over a corner counts.
                    capture = pg.evaluate("rec.saveTrainingView()")
                    try:
                        after = None
                        for i in range(prefix * 5, k, 90):
                            block = rows[i : min(i + 90, k)]
                            after = pg.evaluate(
                                """items=>{let after;for(const [fr,cmd,odo] of items){
                              rec.takeTrainingInstruments();const {info:r}=rec.trialStep(cmd);
                              if(r.frame!==fr+12||Math.abs(r.odometerM-odo)>1e-6||r.collisions||r.contacts.contacts||
                                r.disabled||r.motion!=='road'||r.signalCrossings.some(q=>q.aspect==='red'))throw Error('Changed reference');
                              after={remainingM:r.remainingM,frame:r.frame};
                            }return after;}""",
                                [
                                    [fr, cmd, rows[i + j + 1][2]]
                                    for j, (fr, cmd, *_) in enumerate(block)
                                ],
                            )
                        if after is None or after["frame"] != metric["frame"]:
                            raise ValueError("Unpaired teacher endpoint")
                    finally:
                        pg.evaluate("id=>rec.restoreTrainingView(id)", capture)
                        pg.evaluate("id=>rec.releaseTrainingView(id)", capture)
                    gain = after["remainingM"] - metric["remainingM"]
                    gate = dict(
                        seconds=report["seconds"],
                        originalRemainingM=after["remainingM"],
                        candidateRemainingM=metric["remainingM"],
                        gainM=gain,
                        passed=gain >= minimum_gain,
                    )
                    (out / "focused.json").write_text(json.dumps(gate, indent=2))
                if (
                    report["done"]
                    or gate is not None
                    and not gate["passed"]
                    or report["seconds"] > card["actualEnd"][0] / 60
                ):
                    break
            tape = cc + pg.evaluate("search.result()")["controls"]
            if any(f != k * 12 for k, (f, c) in enumerate(tape)):
                raise ValueError("Incomplete candidate tape")
            (out / f"{seed}-controls.jsonl").write_text(
                "".join(json.dumps(q) + "\n" for q in tape)
            )
            summary = dict(
                seed=seed,
                source=sha(source),
                prefixSeconds=prefix,
                queueOptions=queue_options,
                secondMerge=second_merge,
                focused=gate,
                search=report,
                originalSeconds=card["actualEnd"][0] / 60,
            )
            (out / "comparison.json").write_text(json.dumps(summary, indent=2))
            print(summary, flush=True)
        finally:
            b.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--url", required=True)
    for k in ("seed", "prefix", "check"):
        p.add_argument("--" + k, required=True, type=int)
    p.add_argument("--minimum-gain", type=float, default=18.0)
    p.add_argument("--queue-options",action="store_true")
    p.add_argument("--second-merge",action="store_true")
    run(**vars(p.parse_args()))
