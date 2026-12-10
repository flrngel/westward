"""Drive two native policies from the same traffic, wheel and camera state."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from playwright.sync_api import sync_playwright
from collect_commitment_returns import drive, observe
from collect_fresh_choices import CollectionPolicy
from paired_policy_change import bound, digest
from drivers.local_vision.direct_policy import SensorPolicy
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.visible_lead_forecast import FILE, LeadClearance


def trial(page, model, checkpoint, seed, nav, seconds, log):
    initial = page.evaluate("rec.trialState()")
    pol = CollectionPolicy(nav, random.Random(seed))
    model.engine.adapter = ManeuverAdapter(checkpoint)
    pol.model = model
    pol.planner.compare_visible_lanes = model.engine.adapter.lanes is not None
    pol.decision_input_schema = "road"
    from drivers.local_vision.learned_preview import FILE as PREVIEW_FILE, PreviewForest

    preview = checkpoint / PREVIEW_FILE
    pol.learned_preview = PreviewForest(preview) if preview.is_file() else None
    shard = checkpoint / FILE
    pol.following_calibration = LeadClearance(shard) if shard.exists() else None
    counts = Counter()
    recent = []
    incidents = [0] * 6
    for k in range(5 * seconds):
        if k % 20 == 0:
            bound()
        rgb, bus = observe(page)
        cam = hashlib.sha256(rgb).hexdigest()
        if k == 0:
            start = {"initial": initial, "cameraSHA256": cam, "bus": bus}
        cmd, _, _, row = pol.decide(rgb, bus)
        event = row["decisionInterval"]
        menu = row["modelInput"]["feasiblePaths"]
        if event["authority"] == "guard" and list(menu) != ["yield"]:
            raise ValueError("Unexpected guard decision")
        option = "track_lane" if pol.learned_preview is not None else "follow"
        offered = (
            option in menu
            if option == "track_lane"
            else menu.get(option, {}).get("cameraVerifiedLeadMotion", False)
        )
        counts["calls"] += int(event["modelCalled"])
        counts["offered"] += int(offered)
        counts["selectedWhenOffered"] += int(offered and event["maneuver"] == option)
        state = drive(page, cmd)
        incidents = list(map(max, incidents, state["incidents"]))
        if not any(incidents) and state["frame"] != initial["traffic"]["frame"] + 12 * (
            k + 1
        ):
            raise ValueError("Skipped native interval")
        rec = dict(
            frame=state["frame"],
            camera=cam,
            command=cmd,
            maneuver=event["maneuver"],
            offered=offered,
            incidents=state["incidents"],
            remainingM=state["remainingM"],
        )
        print(json.dumps(rec), file=log)
        recent.append((cam, cmd))
        if any(incidents):
            break
    metrics = dict(
        counts=counts,
        incidents=incidents,
        frames=12 * len(recent),
        progressM=initial["remainingM"] - state["remainingM"],
    )
    return start, recent, metrics


def compare(reference, candidate, out, url, seed, sites, seconds):
    if seed == 61583 or seconds <= 0 or not sites:
        raise ValueError("Use an independent trial")
    out.mkdir(parents=True, exist_ok=True)
    report = dict(
        seed=seed,
        seconds=seconds,
        reference=digest(reference),
        candidate=digest(candidate),
        sites={},
    )
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/native-follow",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            page.goto(url.rstrip("/") + "/native-follow")
            nav = page.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');
                    window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});
                    return rec.itinerary}""",
                seed,
            )
            model = SensorPolicy(
                nav, checkpoint=reference, decision_input_schema="road"
            ).model
            for site in sites:
                arms = []
                nav = page.evaluate(
                    "v=>rec.resetTrial(v)", {"seed": seed, "station": site}
                )
                capture = page.evaluate("rec.saveTrainingView()")
                try:
                    for label, weights in (
                        ("reference", reference),
                        ("candidate", candidate),
                    ):
                        page.evaluate("id=>rec.restoreTrainingView(id)", capture)
                        with (out / f"{site}-{label}.jsonl").open("w") as log:
                            arms.append(
                                trial(page, model, weights, seed, nav, seconds, log)
                            )
                finally:
                    page.evaluate("id=>rec.releaseTrainingView(id)", capture)
                if arms[0][0] != arms[1][0]:
                    raise ValueError("Different pre-drive cameras, traffic or wheels")
                divergence = None
                for k, ((ca, a), (cb, b)) in enumerate(zip(arms[0][1], arms[1][1])):
                    if ca != cb:
                        raise ValueError(
                            "Physical arms diverged before the measured command"
                        )
                    if a != b:
                        divergence = 12 * k
                        break
                ra, rb = (arm[2] for arm in arms)
                d = rb["progressM"] - ra["progressM"]
                report["sites"][site] = dict(
                    reference=ra,
                    candidate=rb,
                    firstChangedFrame=divergence,
                    firstCamera=arms[0][0]["cameraSHA256"],
                    gainM=round(d, 3),
                )
                print(site, report["sites"][site], flush=True)
                (out / "comparison.json").write_text(json.dumps(report, indent=2))
        finally:
            browser.close()
    scores = list(report["sites"].values())
    report["passed"] = (
        all(
            not any(z["candidate"]["incidents"])
            and z["candidate"]["frames"] == 60 * seconds
            for z in scores
        )
        and sum(z["gainM"] for z in scores) >= 8
        and any(
            z["firstChangedFrame"] is not None and z["candidate"]["counts"]["offered"]
            for z in scores
        )
    )
    (out / "comparison.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "candidate", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--sites", type=int, nargs="+", required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--url", required=True)
    compare(**vars(p.parse_args()))
