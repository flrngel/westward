"""Rebuild the actual camera decision and independently inspect traffic around a long native hold."""

import argparse, hashlib, json, random, itertools
from pathlib import Path
import cv2
from playwright.sync_api import sync_playwright
from collect_commitment_returns import observe, drive
from collect_fresh_choices import CollectionPolicy
from paired_policy_change import bound


class Recorded:
    def system_one(self, state, query, media):
        names = state["feasiblePaths"]
        if self.choice not in names:
            raise ValueError("The originally recorded maneuver is no longer offered")
        return {
            "answers": {
                "maneuver": {
                    "choice": self.choice,
                    "probabilities": {n: float(n == self.choice) for n in names},
                }
            }
        }


def records(path):
    with path.open() as f:
        for l in f:
            yield json.loads(l)


def run(url, prefix, fork, out, arm, shadow_return=False, shadow_ticks=None):
    if shadow_ticks is not None and (not shadow_return or shadow_ticks < 1):
        raise ValueError("Partial horizons are for camera menu debugging only")
    receipt = json.loads((prefix / "comparison.json").read_text())
    q = json.loads((fork / "comparison.json").read_text())
    common = ("seed", "reference", "sourceFrame", "firstExposure")
    if (
        not all(q[k] == receipt[k] for k in common)
        or q["seed"] == 61583
        or receipt["prefixSHA256"]
        != hashlib.sha256((prefix / "prefix.jsonl").read_bytes()).hexdigest()
    ):
        raise ValueError(
            "Native policy fork does not share this exact independent prefix"
        )
    site = q["searched"][-1]["startM"]
    out.mkdir(parents=True, exist_ok=True)
    stats = {"prefix": 0, "arm": 0, "scenes": 0}
    with sync_playwright() as pw:
        cv2.setNumThreads(1)
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/native-hold-review",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            page.goto(url.rstrip("/") + "/native-hold-review")
            page.evaluate(
                "async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})}",
                q["seed"],
            )
            plan = page.evaluate(
                "v=>rec.resetTrial(v)", {"seed": q["seed"], "station": site}
            )
            pol = CollectionPolicy(plan, random.Random(q["seed"]))
            pol.model = Recorded()
            pol.planner.observe_taper_returns = shadow_return
            pol.decision_input_schema = "road"
            with (out / "scenes.jsonl").open("w") as f:
                for phase, path in (
                    ("prefix", prefix / "prefix.jsonl"),
                    ("arm", fork / f"{arm}.jsonl"),
                ):
                    for k, e in enumerate(
                        itertools.islice(
                            records(path), shadow_ticks if phase == "arm" else None
                        )
                    ):
                        if k % 32 == 0:
                            bound()
                        rgb, bus = observe(page)
                        raw = hashlib.sha256(rgb).hexdigest()
                        if raw != e["camera"]:
                            raise ValueError(f"Changed {phase} camera at tick {k}")
                        pol.model.choice = e["maneuver"]
                        cmd, _, _, row = pol.decide(rgb, bus)
                        iv = row["decisionInterval"]
                        if (
                            cmd != e["command"]
                            or iv["maneuver"] != e["maneuver"]
                            or iv["modelCalled"] != e["modelCalled"]
                        ):
                            if not shadow_return:
                                raise ValueError(f"Changed {phase} action at tick {k}")
                            stats["shadowDecisionDifferences"] = (
                                stats.get("shadowDecisionDifferences", 0) + 1
                            )
                        s = row["modelInput"]
                        sc = row["roadScene"]
                        # The evaluator reads traffic only after the policy has submitted its controls.
                        if phase == "arm" and k % 5 == 0:
                            world = page.evaluate("rec.trialState().traffic")
                            w = {
                                "input": s,
                                "actors": sc["actors"],
                                "plans": [
                                    {
                                        kk: plan.get(kk)
                                        for kk in (
                                            "name",
                                            "allowed",
                                            "targetMps",
                                            "reason",
                                            "conflict",
                                            "path",
                                            "timed",
                                        )
                                    }
                                    for plan in sc["plans"]
                                ],
                                "lane": sc.get("lane"),
                                "laneOffset": sc.get("laneOffsetFromItineraryM"),
                                "observation": row["observation"],
                                "frame": world["frame"],
                                "traffic": world["actors"],
                                "signals": world["signals"],
                                "choice": pol.model.choice,
                                "authority": iv["authority"],
                                "cameraSHA": raw,
                                **(
                                    {
                                        "returnObservation": pol.planner.return_observation
                                    }
                                    if shadow_return
                                    else {}
                                ),
                            }
                            if k == 0 or (
                                k % 100 == 0
                                and abs(s["vehicle"]["wheelSpeedMps"]) < 0.5
                            ):
                                (out / f"{world['frame']}.jpg").write_bytes(rgb)
                            f.write(json.dumps(w) + "\n")
                            stats["scenes"] += 1
                        state = drive(page, e["command"] if shadow_return else cmd)
                        expected = (
                            e["remainingM"]
                            if phase == "prefix"
                            else e["state"]["remainingM"]
                        )
                        frame = (
                            e["frame"] + 12
                            if phase == "prefix"
                            else e["state"]["frame"]
                        )
                        if (
                            abs(expected - state["remainingM"]) > 1e-7
                            or frame != state["frame"]
                            or (
                                phase == "arm"
                                and e["state"]["incidents"] != state["incidents"]
                            )
                        ):
                            raise ValueError(f"Changed {phase} physics at tick {k}")
                        stats[phase] += 1
        finally:
            browser.close()
    if stats["prefix"] * 12 != q["sourceFrame"] or stats["arm"] != min(
        q["arms"][arm]["frames"] // 12, shadow_ticks or q["arms"][arm]["frames"] // 12
    ):
        raise ValueError("Truncated native comparison")
    (out / "verified.json").write_text(
        json.dumps(
            {
                **stats,
                "reference": q["reference"],
                "candidate": q["candidate"],
                "seed": q["seed"],
                "armName": arm,
                "shadowReturnReplay": shadow_return,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("fork", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--arm", choices=["reference", "candidate"], default="candidate")
    p.add_argument(
        "--shadow-return",
        action="store_true",
        help="Measure proposed return paths while replaying the unchanged historical commands",
    )
    p.add_argument("--shadow-ticks", type=int)
    run(**vars(p.parse_args()))
