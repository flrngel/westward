"""Sample the evolution of a feasible passing decision without consulting its driving outcome."""

import gzip
import json
from pathlib import Path

from camera_prehistory import CameraHistory
from drivers.local_vision.route_lane_policy import options


def candidates(root, seed, returning=False):
    h = CameraHistory()
    photos, result, last_offer = set(), [], None
    first = last_saved = -1
    last_signature = None
    for line in gzip.open(root / str(seed) / "camera-choices.jsonl.gz", "rt"):
        q = json.loads(line)
        fr, s, sc = q["frame"], q["state"], q["scene"]
        past = h.add(fr)
        photos.add(fr)
        if past < 5 or q["changing"] or s["vehicle"]["gear"] != "D":
            continue
        names = list(s["feasiblePaths"])
        through, modes = options(names, s)
        plans = {p["name"]: p for p in sc["plans"] if p["allowed"]}
        offset = sc["laneOffsetFromItineraryM"]
        shifts = {n: (1 if offset > 0 else -1) if returning else plans[n]["targetLaneSide"]
                  for n, mode in modes.items() if mode == ("return" if returning else "entry")
                  and n in plans and ((returning and abs(offset) >= 1.5 and plans[n]["targetLaneSide"] == 0) or
                  (not returning and abs(offset) <= .1 and plans[n]["targetLaneSide"] in (-1, 1)))}
        if not through or not shifts:
            continue
        sig = tuple(sorted(shifts.items()))
        if last_offer is None or fr - last_offer > 60 or sig != last_signature:
            first, last_saved = fr, -1000
        last_offer, last_signature = fr, sig
        # Only actual model requests are supervised. Keep distinct observed moments
        # during a sustained opportunity, including ones on opposite sides of a bin.
        if not s["temporal"]["trigger"] or fr - last_saved < 36:
            continue
        last_saved = fr
        result.append(dict(seed=seed, frame=fr, section=first, choices=shifts,
                    station=q["observation"]["routeEstimate"]["stationM"], state=s, query=q["query"],
                    pixels=q["pixels"], menu=names, image=str(Path(str(seed))/q["image"])))
    return photos, result
