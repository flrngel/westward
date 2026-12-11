"""Capture the actual answer-space margins from the original D1 with production pass wording."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
from check_focus import frozen_model
from local_fit import infer,capture
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.memory_pressure import require_headroom
from drivers.local_vision.passing_cost import THROUGH


def source_digest(p,parent):
    return hashlib.sha256(p.read_bytes()+(parent/WEIGHTS).read_bytes()).hexdigest()


def extract(root,src,parent):
    model=None
    head=ManeuverAdapter(parent)
    for group in ("train","validation","test"):
        p=src/(group+".jsonl");digest=source_digest(p,parent)
        dest=src/(group+"-"+digest+".npz")
        if dest.is_file():
            continue
        scores=[];acts=Counter();dt=0.;seen=set()
        for r in map(json.loads,p.open()):
            require_headroom()
            ex=r["input"];state=ex["state"];key=(ex["seed"],ex["section"],ex["frame"])
            if ex["seed"]==61583 or key in seen:
                raise ValueError("Invalid training exposure")
            seen.add(key)
            names=tuple(state["feasiblePaths"])
            if model is None:model=frozen_model()
            with capture(model.engine) as slot:
                out=infer(model,root,ex)
            hidden=slot["hidden"]
            p0=np.array([out["probabilities"][k] for k in names])
            prob=head.base_probabilities(names,hidden,state,p0)
            if not np.isfinite(prob).all() or abs(sum(prob)-1)>.00001:
                raise ValueError("Uncalibrated answer")
            scores.append(np.r_[prob,np.zeros(12-len(names)),hidden])
            chosen=names[np.argmax(prob)]
            acts[chosen]+=1
            if chosen in (*THROUGH,r["name"]):
                dt+=max(0.,r["seconds"]*(-1 if chosen==r["name"]else 1))
        np.savez_compressed(dest,scores=np.stack(scores))
        print(group,dict(acts),"cumulative paired oracle regret",round(dt,3),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","src","parent"):
        p.add_argument(k,type=Path)
    extract(**vars(p.parse_args()))
