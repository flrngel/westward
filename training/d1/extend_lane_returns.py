"""Measure a three-minute lane choice only after reproducing the original physical pair."""

import argparse
import json
from pathlib import Path

from collect_lane_choices import SEEDS
from playwright.sync_api import sync_playwright


def run(url, clips, corpus, output):
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = br.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/lasting-passes",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            page.goto(url.rstrip("/") + "/lasting-passes")
            page.evaluate(
                """async s=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed:s})}""",
                SEEDS[0],
            )
            for root in sorted(
                corpus.iterdir(),
                key=lambda p: tuple(reversed(list(map(int, p.name.split("-"))))),
            ):
                if not (root / "receipt.json").exists():
                    continue
                clip = json.loads((clips / (root.name + ".json")).read_text())
                if clip["seed"] not in SEEDS or clip["seed"] == 61583:
                    raise ValueError("Unregistered traffic seed")
                for f in sorted(root.glob("*/case.json")):
                    q = json.loads(f.read_text())
                    if q["audit"]["afterRecordedPrefix"]:
                        continue
                    dst = output / root.name / f.parent.name
                    dst.mkdir(parents=True, exist_ok=True)
                    target = dst / "long.json"
                    if target.exists():
                        continue
                    state = q["input"]
                    tick = state["frame"] // 12
                    actions = clip["command"][:tick]
                    if (
                        len(actions) != tick
                        or state["seed"] != clip["seed"]
                        or state["section"] != clip["case"]
                        or not q["audit"]["bothOrdersIdentical"]
                    ):
                        raise ValueError("Wrong prefix for long lane trial")
                    status = page.evaluate(
                        """({seed,station,actions})=>{rec.resetTrial({seed,station});let last;for(const a of actions){last=rec.trialStep(a).info;rec.takeTrainingInstruments();if(last.disabled||last.collisions||last.contacts.contacts||last.signalCrossings.some(q=>q.aspect==='red')||last.motion!=='road')throw Error('Invalid prefix');}return [last.frame,last.odometerM]}""",
                        {
                            "seed": clip["seed"],
                            "station": clip["originStation"],
                            "actions": actions,
                        },
                    )
                    results = {}
                    receipt = {
                        "seed": clip["seed"],
                        "section": state["section"],
                        "frame": state["frame"],
                        "matched": False,
                        "pixels": state["pixels"],
                        "horizonSeconds": 180,
                    }
                    if (
                        status[0] == state["frame"]
                        and abs(status[1] - q["audit"]["sourceOdometerM"]) < 1e-6
                    ):
                        for name, prior in q["audit"]["operatorOnlyReturns"].items():
                            side = {"change_left": -1, "change_right": 1}[name]
                            v = [side, prior["station"]]
                            short = page.evaluate("v=>rec.compareLane(...v)", v)
                            if short != prior:
                                receipt["reason"] = (
                                    "The original 65-second pair did not reproduce"
                                )
                                break
                            long = page.evaluate(
                                "v=>rec.compareLane(...v)", [*v, False, 180]
                            )
                            reverse = page.evaluate(
                                "v=>rec.compareLane(...v)", [*v, True, 180]
                            )
                            if long != reverse:
                                raise ValueError(
                                    "The order of the three-minute trial changed its outcome"
                                )
                            results[name] = long
                        else:
                            receipt.update(matched=True, arms=results)
                    else:
                        receipt["reason"] = "The frame or wheel distance differed"
                    target.write_text(json.dumps(receipt, indent=2))
                    print(root.name, state["frame"], receipt["matched"], flush=True)
        finally:
            br.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    for name in ("clips", "corpus", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
