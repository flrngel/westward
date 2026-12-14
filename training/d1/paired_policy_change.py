"""Drive to the first D1 disagreement and compare both native policies in the same scene."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from build import view
from collect_commitment_returns import copy_driver, drive, observe
from collect_fresh_choices import CollectionPolicy
from playwright.sync_api import sync_playwright

from drivers.local_vision.direct_policy import SensorPolicy
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.memory_pressure import (
    FOOTPRINT_LIMIT,
    footprint,
    require_headroom,
)


class Shadow:
    """Read both heads at the same D1 answer slot. Only the reference drives the search."""

    def __init__(self, reference, candidate):
        self.reference, self.candidate = reference, candidate
        self.diverged = False

    def uses(self, names):
        return self.reference.uses(names) or self.candidate.uses(names)

    def predict(self, names, hidden, state, raw):
        p = self.reference.predict(names, hidden, state, raw)
        q = self.candidate.predict(names, hidden, state, raw)
        self.diverged |= np.argmax(p) != np.argmax(q)
        return p


def bound():
    require_headroom()
    if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
        raise RuntimeError("Native policy comparison exceeded its memory budget")


def digest(path):
    h = hashlib.sha256()
    for shard in sorted(path.glob("*.safetensors")):
        with shard.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def arm(
    page,
    driver,
    model,
    head,
    data,
    snapshot,
    exposure,
    samples,
    initial,
    seconds,
    stream,
    resume_reference=None,
    switch_tick=None,
    first_alternative=None,
):
    page.evaluate("id=>rec.restoreTrainingView(id)", snapshot)
    raw, unread = observe(page)
    if raw != exposure or unread or page.evaluate("rec.trialState()") != initial:
        raise ValueError("The sensor or physical state changed at the fork")
    policy = copy_driver(driver, model)
    policy.initial_alternative = first_alternative
    model.engine.adapter = head
    incidents = [0] * 6
    calls = 0
    first = None
    for k in range(5 * seconds):
        if k % 20 == 0:
            bound()
        if resume_reference is not None and k == switch_tick:
            model.engine.adapter = resume_reference
        rgb, bus = (exposure, samples) if k == 0 else observe(page)
        cmd, _, _, row = policy.decide(rgb, bus)
        if k == 0:
            if any(
                row[f] != data[f]
                for f in ("modelInput", "modelQuery", "modelViewSHA256")
            ):
                raise ValueError("Native heads received different inputs")
            first = row["decisionInterval"]["maneuver"]
        if row["decisionInterval"]["authority"] == "guard" and list(
            row["modelInput"]["feasiblePaths"]
        ) != ["yield"]:
            raise ValueError("Nonmandatory guard intervention")
        state = drive(page, cmd)
        if (
            state["frame"] != initial["traffic"]["frame"] + (k + 1) * 12
            and not state["incidents"][3]
        ):
            raise ValueError("Missing control interval")
        calls += int(row["decisionInterval"]["modelCalled"])
        incidents = list(map(max, incidents, state["incidents"]))
        stream.write(
            json.dumps(
                {
                    "state": state,
                    "command": cmd,
                    "camera": hashlib.sha256(rgb).hexdigest(),
                    "maneuver": row["decisionInterval"]["maneuver"],
                    "modelCalled": row["decisionInterval"]["modelCalled"],
                    "authority": row["decisionInterval"]["authority"],
                    "feasible": list(row["modelInput"]["feasiblePaths"]),
                    "constraint": row["modelInput"]["road"]["constraint"],
                    "signal": row["modelInput"]["road"]["signalForOurApproach"],
                    "denied": [
                        [p["name"], p["reason"], p.get("conflict")]
                        for p in row["roadScene"]["plans"]
                        if not p["allowed"]
                    ],
                }
            )
            + "\n"
        )
        if any(incidents):
            break
    return {
        "firstManeuver": first,
        "frames": state["frame"] - initial["traffic"]["frame"],
        "calls": calls,
        "incidents": incidents,
        "progressM": initial["remainingM"] - state["remainingM"],
    }


def save_source(out, source, rgb, frame, report):
    # Persist exactly what the native model received. Evaluation labels,
    # actors and world positions never enter the reusable camera packet.
    montage = view(
        {
            **source,
            "inputSHA256": report["firstExposure"],
            "observationFrame": frame,
        },
        rgb,
    )
    (out / "first.png").write_bytes(montage)
    packet = {
        "state": source["modelInput"],
        "query": source["modelQuery"],
        "menu": list(source["modelInput"]["feasiblePaths"]),
        "pixels": source["modelViewSHA256"],
        "image": "first.png",
    }
    (out / "first.json").write_text(json.dumps(packet) + "\n")
    report["modelViewSHA256"] = packet["pixels"]
    report["modelInputFileSHA256"] = hashlib.sha256(
        (out / "first.json").read_bytes()
    ).hexdigest()


def check(
    url,
    seed,
    sites,
    search_seconds,
    seconds,
    reference,
    candidate,
    out,
    first_controls=None,
):
    if first_controls is not None and not 1 <= first_controls < seconds * 5:
        raise ValueError("Invalid native continuation boundary")
    if seed == 61583 or not sites or min(search_seconds, seconds) <= 0:
        raise ValueError("Choose a separate traffic seed and a positive duration")
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": seed,
        "sites": sites,
        "seconds": seconds,
        "searchSecondsPerSite": search_seconds,
        "reference": digest(reference),
        "candidate": digest(candidate),
        "passed": False,
        "candidateControlsBeforeReference": first_controls,
        "searched": [],
    }
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/compare-native-policies",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            page.goto(url.rstrip("/") + "/compare-native-policies")
            plan = page.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});return rec.itinerary}""",
                seed,
            )
            model = SensorPolicy(
                plan, checkpoint=reference, decision_input_schema="road"
            ).model
            from drivers.local_vision.inertial_calibration import WEIGHTS as IMU_FILE, CalibratedGyro
            imu_ref, imu_alt = reference / IMU_FILE, candidate / IMU_FILE
            if imu_ref.exists() != imu_alt.exists() or (imu_ref.exists() and imu_ref.read_bytes() != imu_alt.read_bytes()):
                raise ValueError("A maneuver-only comparison requires identical vehicle sensor calibration")
            imu = CalibratedGyro(imu_ref) if imu_ref.exists() else None
            base = model.engine.adapter
            alt = ManeuverAdapter(candidate)
            shadow = Shadow(base, alt)
            for site in sites:
                plan = page.evaluate(
                    "v=>rec.resetTrial(v)", {"seed": seed, "station": site}
                )
                pol = CollectionPolicy(plan, random.Random(seed))
                pol.harness.inertial_calibration = imu
                pol.model = model
                pol.decision_input_schema = "road"
                model.engine.adapter = shadow
                search = {"startM": site, "calls": 0, "ticks": 0}
                report["searched"].append(search)
                prefix = []
                for k in range(5 * search_seconds):
                    if k % 20 == 0:
                        bound()
                    rgb, bus = observe(page)
                    before = copy_driver(pol, model)
                    shadow.diverged = False
                    cmd, _, _, source = pol.decide(rgb, bus)
                    search["ticks"] += 1
                    search["calls"] += int(source["decisionInterval"]["modelCalled"])
                    if shadow.diverged:
                        ident = page.evaluate("rec.saveTrainingView()")
                        try:
                            initial = page.evaluate("rec.trialState()")
                            report.update(
                                sourceFrame=initial["traffic"]["frame"],
                                firstExposure=hashlib.sha256(rgb).hexdigest(),
                                arms={},
                            )
                            save_source(
                                out, source, rgb, initial["traffic"]["frame"], report
                            )
                            if len(prefix) * 12 != initial["traffic"]["frame"]:
                                raise ValueError(
                                    "Incomplete control prefix before matched exposure"
                                )
                            path = out / "prefix.jsonl"
                            path.write_text(
                                "".join(json.dumps(v) + "\n" for v in prefix)
                            )
                            report["prefixSHA256"] = hashlib.sha256(
                                path.read_bytes()
                            ).hexdigest()
                            for key, adapter in (
                                ("reference", base),
                                ("candidate", alt),
                            ):
                                with (out / (key + ".jsonl")).open("w") as f:
                                    report["arms"][key] = arm(
                                        page,
                                        before,
                                        model,
                                        adapter,
                                        source,
                                        ident,
                                        rgb,
                                        bus,
                                        initial,
                                        seconds,
                                        f,
                                        resume_reference=base
                                        if key == "candidate"
                                        and first_controls is not None
                                        else None,
                                        switch_tick=first_controls,
                                    )
                            a, b = report["arms"].values()
                            if (
                                a["firstManeuver"]
                                != source["decisionInterval"]["maneuver"]
                                or a["firstManeuver"] == b["firstManeuver"]
                                or min(a["calls"], b["calls"]) < 1
                            ):
                                raise ValueError(
                                    "The recorded heads did not choose the measured alternatives"
                                )
                            report["passed"] = (
                                b["frames"] == 60 * seconds
                                and not any(b["incidents"])
                                and (
                                    b["progressM"] >= a["progressM"] + 8
                                    if not any(a["incidents"])
                                    else b["progressM"] > 90
                                )
                            )
                            return report
                        finally:
                            page.evaluate("id=>rec.releaseTrainingView(id)", ident)
                    st = drive(page, cmd)
                    prefix.append(
                        {
                            "frame": st["frame"] - 12,
                            "camera": hashlib.sha256(rgb).hexdigest(),
                            "maneuver": source["decisionInterval"]["maneuver"],
                            "modelCalled": source["decisionInterval"]["modelCalled"],
                            "command": cmd,
                            "remainingM": st["remainingM"],
                        }
                    )
                    if any(st["incidents"]):
                        search["incidents"] = st["incidents"]
                        break
        finally:
            browser.close()
    report["reason"] = "No native decision changed in the registered searches"
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--candidate", required=True, type=Path)
    p.add_argument("--sites", type=float, nargs="+", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--seconds", type=int, default=72)
    p.add_argument(
        "--first-controls",
        type=int,
        help="Use the shared reference after this many candidate controls, for causal training comparisons",
    )
    p.add_argument("--search-seconds", type=int, default=90)
    args = p.parse_args()
    receipt = check(**vars(args))
    (args.out / "comparison.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
