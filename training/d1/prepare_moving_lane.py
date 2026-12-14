"""Bind evaluated lane proposals to their archived raw photograph and native reconstruction."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from build import view


def build(archive, selected, output):
    out = []
    for seed in (8421, 17389, 29443):
        targets = {}
        for l in (selected / f"{seed}.jsonl").open():
            g = json.loads(l)
            if g["frame"] in targets.setdefault(g["section"], {}):
                raise ValueError("Ambiguous lane side")
            targets[g["section"]][g["frame"]] = g
        for sec, seg in enumerate(
            json.loads((archive / str(seed) / "sections.json").read_text())["segments"]
        ):
            if sec not in targets:
                continue
            dst = archive / seg["directory"]
            with ZipFile(dst / "drive.inputs.zip") as media:
                for l in (dst / "drive.jsonl").open():
                    r = json.loads(l)
                    fr = r["observationFrame"]
                    if fr > max(targets[sec]):
                        break
                    if fr not in targets[sec]:
                        continue
                    q = targets[sec][fr]
                    rgb = media.read(f"{fr:07}.jpg")
                    if (
                        hashlib.sha256(rgb).hexdigest() != q["camera"]
                        or q["camera"] != r["inputSHA256"]
                    ):
                        raise ValueError("Changed archive photograph")
                    view(r, rgb)
                    out.append(
                        dict(
                            type="moving_queue_pair",
                            seed=seed,
                            section=sec,
                            frame=fr,
                            station=r["observation"]["routeEstimate"]["stationM"],
                            pixels=r["modelViewSHA256"],
                            exposureSHA256=q["camera"],
                            side=q["side"],
                            pair=q["pair"],
                        )
                    )
    output.write_text(json.dumps(out))
    print(len(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "selected", "output"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
