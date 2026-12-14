"""Share one native D1 search across candidate heads and fork actual controls at each first disagreement."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright
from collect_commitment_returns import observe, copy_driver, drive
from collect_fresh_choices import CollectionPolicy
from paired_policy_change import arm, bound, digest, save_source
from drivers.local_vision.direct_policy import SensorPolicy
from drivers.local_vision.maneuver_head import ManeuverAdapter


class Family:
    def __init__(self, base, group):
        self.base, self.group = base, group
        self.changed = {}

    def uses(self, names):
        return self.base.uses(names) or any(q.uses(names) for q in self.group.values())

    def predict(self, names, hidden, state, raw):
        p = self.base.predict(names, hidden, state, raw)
        for name, head in self.group.items():
            z = head.predict(names, hidden, state, raw)
            if np.argmax(p) != np.argmax(z):
                self.changed[name] = names[int(np.argmax(z))]
        return p


def run(url, seed, sites, seconds, search_seconds, reference, candidates, out):
    if (
        seed == 61583
        or len(set(sites)) != len(sites)
        or not 1 <= len(candidates) <= 4
        or min(seconds, search_seconds) < 1
    ):
        raise ValueError(
            "Use independent traffic, distinct sites and a bounded family of checkpoints"
        )
    out.mkdir(parents=True, exist_ok=True)
    roles = {digest(p): p for p in candidates}
    if len(roles) != len(candidates) or digest(reference) in roles:
        raise ValueError("Repeated native policy")
    full = {
        "seed": seed,
        "sites": sites,
        "seconds": seconds,
        "searchSeconds": search_seconds,
        "reference": digest(reference),
        "checkpointPaths": {h: str(p) for h, p in roles.items()},
        "events": [],
        "searched": [],
    }

    def publish():
        f = out / "family.partial"
        f.write_text(json.dumps(full, indent=2) + "\n")
        f.replace(out / "family.json")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/native-family",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            page.goto(url.rstrip("/") + "/native-family")
            nav = page.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});return rec.itinerary}""",
                seed,
            )
            model = SensorPolicy(
                nav, checkpoint=reference, decision_input_schema="road"
            ).model
            base = model.engine.adapter
            heads = {h: ManeuverAdapter(p) for h, p in roles.items()}
            for site in sites:
                nav = page.evaluate(
                    "v=>rec.resetTrial(v)", dict(station=site, seed=seed)
                )
                pending = dict(heads)
                shadow = Family(base, pending)
                pol = CollectionPolicy(nav, random.Random(seed))
                pol.model = model
                pol.decision_input_schema = "road"
                model.engine.adapter = shadow
                for tick in range(5 * search_seconds):
                    if tick % 20 == 0:
                        bound()
                    rgb, bus = observe(page)
                    before = copy_driver(pol, model)
                    shadow.changed = {}
                    cmd, _, _, source = pol.decide(rgb, bus)
                    if shadow.changed:
                        frame = tick * 12
                        folder = out / f"{site:g}-{frame}"
                        folder.mkdir()
                        snap = page.evaluate("rec.saveTrainingView()")
                        try:
                            ac = page.evaluate("rec.trialState()")
                            if ac["traffic"]["frame"] != frame:
                                raise ValueError("Skipped source frames")
                            event = dict(
                                site=site,
                                sourceFrame=frame,
                                firstExposure=hashlib.sha256(rgb).hexdigest(),
                                arms={},
                            )
                            save_source(folder, source, rgb, frame, event)
                            for name, head in [
                                ("reference", base),
                                *[(h, heads[h]) for h in shadow.changed],
                            ]:
                                with (folder / (name + ".jsonl")).open("w") as stream:
                                    result = arm(
                                        page,
                                        before,
                                        model,
                                        head,
                                        source,
                                        snap,
                                        rgb,
                                        bus,
                                        ac,
                                        seconds,
                                        stream,
                                    )
                                expect = (
                                    source["decisionInterval"]["maneuver"]
                                    if name == "reference"
                                    else shadow.changed[name]
                                )
                                if (
                                    result["firstManeuver"] != expect
                                    or result["calls"] < 1
                                ):
                                    raise ValueError(
                                        "Arm did not apply the compared D1 choice"
                                    )
                                event["arms"][name] = result
                            full["events"].append(event)
                            publish()
                            for h in list(shadow.changed):
                                pending.pop(h)
                            print(
                                site,
                                frame,
                                {
                                    k[:10]: round(a["progressM"], 2)
                                    for k, a in event["arms"].items()
                                },
                                flush=True,
                            )
                        finally:
                            page.evaluate("id=>rec.restoreTrainingView(id)", snap)
                            page.evaluate("id=>rec.releaseTrainingView(id)", snap)
                        model.engine.adapter = shadow
                        if not pending:
                            break
                    state = drive(page, cmd)
                    if any(state["incidents"]):
                        break
                full["searched"].append(
                    {"site": site, "ticks": tick + 1, "unchanged": list(pending)}
                )
                publish()
        finally:
            browser.close()
    full["complete"] = True
    publish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--sites", nargs="+", required=True, type=float)
    p.add_argument("--seconds", type=int, default=115)
    p.add_argument("--search-seconds", type=int, default=115)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--candidates", required=True, type=Path, nargs="+")
    run(**vars(p.parse_args()))
