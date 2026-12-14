"""Compare abandoning or briefly holding an actual transfer, then return control to native D1."""

import argparse, hashlib, json, random
from pathlib import Path
from playwright.sync_api import sync_playwright
from collect_commitment_returns import copy_driver, drive, observe
from collect_fresh_choices import CollectionPolicy
from drivers.local_vision.direct_policy import SensorPolicy
from paired_policy_change import arm, bound, digest, save_source
from review_native_hold import Recorded, records


def run(url, source, checkpoint, out, at, seconds):
    q = json.loads((source / "comparison.json").read_text())
    if (
        q["seed"] == 61583
        or q["candidateControlsBeforeReference"] != 1
        or digest(checkpoint) != q["reference"]
        or hashlib.sha256((source / "prefix.jsonl").read_bytes()).hexdigest()
        != q["prefixSHA256"]
    ):
        raise ValueError("Require a verified, independent native continuation")
    tape = list(records(source / "prefix.jsonl")) + list(
        records(source / "candidate.jsonl")
    )
    if not at or any(
        f % 12
        or f <= q["sourceFrame"]
        or f + 60 * seconds > 12 * len(tape)
        or tape[f // 12]["maneuver"] != "abort_change"
        or not tape[f // 12]["modelCalled"]
        for f in at
    ):
        raise ValueError(
            "Register real native aborts with a complete archival continuation"
        )
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = b.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/abort-study",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            page.goto(url.rstrip("/") + "/abort-study")
            page.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})}""",
                q["seed"],
            )
            plan = page.evaluate(
                "v=>rec.resetTrial(v)",
                dict(seed=q["seed"], station=q["searched"][-1]["startM"]),
            )
            pol = CollectionPolicy(plan, random.Random(q["seed"]))
            pol.model = Recorded()
            pol.decision_input_schema = "road"
            model = SensorPolicy(
                plan, checkpoint=checkpoint, decision_input_schema="road"
            ).model
            head = model.engine.adapter
            for k, e in enumerate(tape):
                if k % 20 == 0:
                    bound()
                rgb, bus = observe(page)
                f = k * 12
                if hashlib.sha256(rgb).hexdigest() != e["camera"]:
                    raise ValueError(f"Camera drift at {f}")
                if f in at:
                    pre = copy_driver(pol)
                    pre.model = model
                    native = copy_driver(pre, model)
                    cmd, _, _, row = native.decide(rgb, bus)
                    if (
                        row["decisionInterval"]["maneuver"] != e["maneuver"]
                        or cmd != e["command"]
                        or list(row["modelInput"]["feasiblePaths"]) != e["feasible"]
                    ):
                        raise ValueError(
                            "The native parent no longer reproduces the selection"
                        )
                    place = out / str(f)
                    place.mkdir(exist_ok=True)
                    initial = page.evaluate("rec.trialState()")
                    snap = page.evaluate("rec.saveTrainingView()")
                    z = {"firstExposure": hashlib.sha256(rgb).hexdigest()}
                    save_source(place, row, rgb, f, z)
                    z["arms"] = {}
                    try:
                        for name in ("abort_change", "yield", "creep"):
                            if name not in e["feasible"]:
                                continue
                            file = place / (name + ".jsonl")
                            with file.open("w") as w:
                                z["arms"][name] = arm(
                                    page,
                                    pre,
                                    model,
                                    head,
                                    row,
                                    snap,
                                    rgb,
                                    bus,
                                    initial,
                                    seconds,
                                    w,
                                    first_alternative=name
                                    if name != "abort_change"
                                    else None,
                                )
                            if name == "abort_change":
                                n = 0
                                for j, t in enumerate(records(file)):
                                    old = tape[k + j]
                                    if any(
                                        t[a] != old[a]
                                        for a in (
                                            "camera",
                                            "command",
                                            "maneuver",
                                            "state",
                                        )
                                    ):
                                        raise ValueError(
                                            f"Native continuation diverged at tick {j}"
                                        )
                                    n += 1
                                if n != seconds * 5:
                                    raise ValueError("Partial native reference")
                        results[f] = z
                        (out / "returns.json").write_text(
                            json.dumps(
                                dict(complete=False, seed=q["seed"], events=results),
                                indent=2,
                            )
                        )
                    finally:
                        page.evaluate("id=>rec.restoreTrainingView(id)", snap)
                        _, pending = observe(page)
                        if pending or page.evaluate("rec.trialState()") != initial:
                            raise ValueError("Failed to restore original traffic")
                        page.evaluate("id=>rec.releaseTrainingView(id)", snap)
                pol.model.choice = e["maneuver"]
                cmd, _, _, row = pol.decide(rgb, bus)
                if (
                    cmd != e["command"]
                    or row["decisionInterval"]["modelCalled"] != e["modelCalled"]
                ):
                    raise ValueError(f"Historical command mismatch at {f}")
                state = drive(page, cmd)
                expected = (
                    e.get("remainingM")
                    if f < q["sourceFrame"]
                    else e["state"]["remainingM"]
                )
                if abs(expected - state["remainingM"]) > 1e-7:
                    raise ValueError("Physical origin changed")
                if f == max(at):
                    break
        finally:
            b.close()
    (out / "returns.json").write_text(
        json.dumps(
            dict(
                complete=True,
                seed=q["seed"],
                reference=q["reference"],
                seconds=seconds,
                events=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "checkpoint", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--at", nargs="+", type=int, required=True)
    p.add_argument("--seconds", type=int, default=72)
    p.add_argument("--url", required=True)
    run(**vars(p.parse_args()))
