"""Actual D1 return-or-remain decisions, with no selection by simulated outcome."""
import gzip,json,math,hashlib
from pathlib import Path
from camera_prehistory import CameraHistory

def return_candidates(root,seed):
    photos=set();windows={};h=CameraHistory()
    for l in gzip.open(root/str(seed)/"camera-choices.jsonl.gz","rt"):
        q=json.loads(l);s=q["state"];fr=q["frame"];photos.add(fr);history=h.add(fr);sc=q["scene"]
        offset=sc["laneOffsetFromItineraryM"]
        if history<5 or q["changing"] or abs(offset)<1.5 or not s["temporal"]["trigger"] or s["vehicle"]["gear"]!="D":continue
        names=list(s["feasiblePaths"])
        if not any(n in names for n in ("proceed","follow","slow_for_traffic","approach_stop","creep")):continue
        returning=[p for p in sc["plans"] if p["allowed"] and p["name"] in ("change_left","change_right") and p["targetLaneSide"]==0]
        if len(returning)!=1:continue
        if fr//600 in windows:continue
        side=1 if offset>0 else -1;p=returning[0]
        if (p["name"]=="change_left")!=(side==1):raise ValueError("Inconsistent return direction")
        windows[fr//600]=dict(seed=seed,frame=fr,section=fr//5400,station=q["observation"]["routeEstimate"]["stationM"],
          choices={p["name"]:side},state=s,query=q["query"],menu=names,pixels=q["pixels"],image=str(Path(str(seed))/q["image"]))
    order=lambda item:hashlib.sha256(f"{seed}/return/{item[0]}".encode()).digest()
    return photos,sorted([v for k,v in sorted(windows.items(),key=order)[:50]],key=lambda q:q["frame"])
