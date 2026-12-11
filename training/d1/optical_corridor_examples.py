"""Match dense independently replayed traffic to the current and preceding reconstructed camera tracks."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from demonstration_seeds import SEEDS
from drivers.local_vision.camera_corridor_tracks import TrackHistory
from teacher_queue_returns import sha


def collect(cams,ground,out,seed):
    if seed not in SEEDS:raise ValueError("Unregistered seed")
    cap=cams/str(seed);lab=ground/str(seed);orig=json.loads((cap/"complete.json").read_text());card=json.loads((lab/"receipt.json").read_text())
    if orig["source"]!=card["tape"] or card["labels"]!=sha(lab/"labels.npz"):raise ValueError("Different physical drive")
    with np.load(lab/"labels.npz",allow_pickle=False) as d:
        frames=d["frames"];windows=set(map(int,d["windows"]));truth=d["truth"];base=d["baseline"]
    X=[];B=[];Y=[];M=[];h=TrackHistory()
    for j,l in enumerate(gzip.open(cap/"camera-choices.jsonl.gz","rt")):
        q=json.loads(l);fr=q["frame"];o=q["observation"];s=q["state"];sc=q["scene"];vi=o["vision"];v=o["vehicle"]
        if frames[j]!=fr:raise ValueError("Wrong camera clock")
        obs=h.update(fr/60,v,vi,sc["actors"])
        if j not in windows:continue
        if obs is None:raise ValueError("Lost previous optical exposures")
        X.append([x for x,b in obs]);B.append([b for x,b in obs]);Y.append(truth[j]);gap=vi["frontGapM"]
        # The deployment mask uses only this exposure's camera evidence, measured motion and signal.
        permit=(gap is not None and 2.95<=gap<=24. and vi["rangeObserved"] and not vi.get("provisionalRange") and
            0<=v["wheelSpeedMps"]<14 and abs(v["yawRateDegS"])<5 and v["gear"]=="D" and not q["changing"]
            and not sc["rule"] and not sc["crosswalk"] and sc["stopPositionM"] is None
            and not o["surround"]["cornerHazard"] and not sc["occludedSides"] and sc["signal"]["aspect"] not in ("red","amber"))
        M.append([fr,v["wheelSpeedMps"],base[j,0],base[j,1],permit,list(s["feasiblePaths"])==["yield"],s["navigation"]["limitMph"]*.44704])
    out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/f"{seed}.npz",x=np.array(X,dtype="f4"),base=np.array(B,dtype="f4"),y=Y,m=M)
    print(seed,len(X),int(np.sum(np.asarray(M)[:,4])),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("cams","ground","out"):p.add_argument(n,type=Path)
    p.add_argument("--seed",required=True,type=int);collect(**vars(p.parse_args()))
