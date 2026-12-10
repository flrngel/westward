"""Compare ego-compensated windshield flow with physical lead trajectories on separate traffic seeds."""

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from drivers.local_vision.lead_optical_flow import scene_features


def target(history):
    from measure_following_motion import lower_velocity

    speed, found, bumper = lower_velocity(history, joint=True)
    return [bumper, speed] if found else None


def run(archive, out, seed):
    if seed not in (8421, 17389, 29443):
        raise ValueError("Independent data only")
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with (out / f"{seed}.jsonl").open("w") as log:
        for sec, g in enumerate(
            json.loads((archive / str(seed) / "sections.json").read_text())["segments"]
        ):
            src = archive / g["directory"]
            hist = deque(maxlen=6)
            future = deque()
            with (
                ZipFile(src / "drive.inputs.zip") as z,
                (src / "drive.jsonl").open() as drive,
                (src / "episodes/evaluator-traffic.jsonl").open() as ev,
            ):
                for l, t in zip(drive, ev, strict=True):
                    r = json.loads(l)
                    fr = r["observationFrame"]
                    ob = r["observation"]
                    vi = ob["vision"]
                    v = ob["vehicle"]
                    lead = vi.get("mainLead")
                    box = (
                        lead.get("imageBox")
                        if lead and lead["kind"] in ("car", "truck", "bus")
                        else None
                    )
                    im = None
                    if box is not None:
                        rgb = z.read(f"{fr:07}.jpg")
                        if hashlib.sha256(rgb).hexdigest() != r["inputSHA256"]:
                            raise ValueError("Camera mismatch")
                        im = cv2.imdecode(
                            np.frombuffer(rgb, np.uint8), cv2.IMREAD_GRAYSCALE
                        )[:360, :640]
                    hist.append(
                        (
                            fr / 60,
                            im,
                            box,
                            v,
                            {
                                k: vi.get(k)
                                for k in ("frontGapM", "closingMps", "mainLead")
                            },
                        )
                    )
                    feat = (
                        scene_features(hist)
                        if im is not None and fr % 24 == 0
                        else None
                    )
                    truth = json.loads(t)
                    if truth["frame"] != fr:
                        raise ValueError("Evaluator time mismatch")
                    future.append(
                        dict(
                            frame=fr,
                            camera=r["inputSHA256"],
                            truth=truth,
                            samples=r["samples"],
                            bus=v,
                            x=[0, 0, vi["frontGapM"]],
                            features=None if feat is None else feat.tolist(),
                        )
                    )
                    if len(future) >= 13:
                        q = future[0]
                        if q["features"] is not None:
                            print(
                                json.dumps(
                                    dict(
                                        seed=seed,
                                        section=sec,
                                        frame=q["frame"],
                                        camera=q["camera"],
                                        x=q["features"],
                                        y=target(future),
                                    )
                                ),
                                file=log,
                            )
                        future.popleft()
            log.flush()
            print(seed, sec, flush=True)
    (out / f"{seed}-complete.json").write_text(
        json.dumps(
            dict(seed=seed, count=sum(1 for l in (out / f"{seed}.jsonl").open()))
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    run(**vars(p.parse_args()))
