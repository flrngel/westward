# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["playwright"]
# ///
"""Record independent labeled stop episodes from rendered vehicle cameras."""

import argparse
import base64
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.memory_pressure import (
    FOOTPRINT_LIMIT,
    footprint,
    require_headroom,
)


def collect(url, output, control_pairs=False):
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        recording = Path(scratch) / "recording.zip"
        record(url, recording, control_pairs)
        # Publish only complete ZIPs. A concurrent collector keeps its own output.
        os.link(recording, output)


def record(url, output, control_pairs):
    with sync_playwright() as pw, zipfile.ZipFile(output, "x") as archive:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = browser.new_page(viewport={"width": 800, "height": 450})
            page.route(
                "**/stop-collection",
                lambda route: route.fulfill(
                    content_type="text/html", body="<canvas></canvas>"
                ),
            )
            page.goto(url.rstrip("/") + "/stop-collection")
            count = page.evaluate(
                "async () => {const m=await import('/training/inkling/stop-scenes.js'); window.rec=await m.stopScenes(); return rec.count}"
            )
            if control_pairs:
                records = []
                for kind, sites, conditions in (
                    ("sign", count, ("present", "absent")),
                    (
                        "light",
                        page.evaluate("rec.lightCount"),
                        ("red", "amber", "green"),
                    ),
                ):
                    for i in range(sites):
                        require_headroom()
                        if (
                            sys.platform == "darwin"
                            and footprint(os.getpid()) >= FOOTPRINT_LIMIT
                        ):
                            raise RuntimeError("Collector memory limit reached")
                        for distance in (12, 20, 30):
                            for condition in conditions:
                                r = page.evaluate(
                                    "args=>rec.controlExposure(...args)",
                                    [kind, i, distance, condition],
                                )
                                path = f"{kind}/{r['site']}/{distance}/{condition}.jpg"
                                archive.writestr(path, base64.b64decode(r.pop("jpeg")))
                                records.append(
                                    dict(
                                        **r,
                                        file=path,
                                        kind=kind,
                                        distance=distance,
                                        condition=condition,
                                    )
                                )
                        print(kind, i + 1, sites, flush=True)
                archive.writestr("controls.json", json.dumps(records))
                return
            groups = []
            for i in range(count):
                require_headroom()
                if (
                    sys.platform == "darwin"
                    and footprint(os.getpid()) >= FOOTPRINT_LIMIT
                ):
                    raise RuntimeError("Collector memory limit reached")
                meta = page.evaluate("i=>rec.start(i)", i)
                masked = base64.b64decode(page.evaluate("()=>rec.masked()"))
                rows = []
                valid = True
                while True:
                    row = page.evaluate("()=>rec.next()")
                    jpeg = base64.b64decode(row.pop("jpeg"))
                    rows.append((row, jpeg))
                    valid &= row["contacts"] == 0
                    if row["done"]:
                        break
                if (
                    valid
                    and row["passed"]
                    and any(r["evaluation"]["completeStop"] for r, _ in rows)
                ):
                    group = meta["site"]
                    archive.writestr(f"{group}/masked.jpg", masked)
                    for r, j in rows:
                        archive.writestr(f"{group}/{r['frame']}.jpg", j)
                    meta["rows"] = [r for r, _ in rows]
                    groups.append(meta)
                print(
                    meta["site"],
                    meta["split"],
                    len(rows),
                    row["passed"],
                    valid,
                    round(row["evaluation"]["distanceM"], 2),
                    flush=True,
                )
            if {g["split"] for g in groups} != {"train", "validation", "test"}:
                raise RuntimeError("Missing site split")
            archive.writestr("episodes.json", json.dumps(groups))
        finally:
            browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("output", type=Path)
    p.add_argument("--control-pairs", action="store_true")
    a = p.parse_args()
    collect(a.url, a.output, a.control_pairs)
