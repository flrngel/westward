"""Distinguish a moving actor leaving the finite camera path from a stopped vehicle."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from drivers.local_vision.cruise import following_speed_after_step
from drivers.local_vision.trajectory_planner import pedal_acceleration
from measure_corridor import TEACHERS, SECTIONS


def bounds(q):
    # A missing footprint at a future horizon gives no upper bound on
    # travel. The original lower bound remains conservative. Never infer
    # speed for a vehicle absent on the first observation.
    if q["owner"] is None:
        return
    v=q["speed"]
    d=q["meters"]
    rates=[(z-d)/t for z,t in zip(q["future"],(.2,.4,.6,1.),strict=True)]
    seen=[rate for rate,kind in zip(rates,q["kinds"],strict=True) if kind is not None]
    def speed(rate):
        return following_speed_after_step(v,d,max(0.,rate),.2)
    return speed(min(rates)),speed(min(seen,default=float("inf")))


def build(root,archive,out):
    with np.load(archive)as source:
        m=source["meta"]
        x=source["x"]
    if set(m[:,0])!=set(TEACHERS)|set(SECTIONS) or (m[:,0]==61583).any():
        raise ValueError("Unexpected traffic")
    upper=np.full(len(m),np.inf)
    measured=np.zeros(len(m),dtype=bool)
    for seed in np.unique(m[:,0]).astype(int):
        for native in (True,False):
            rows=np.flatnonzero((m[:,0]==seed)&(m[:,7]==native))
            if not len(rows):
                continue
            name=("native-" if native else "instructor-")+str(seed)
            folder=root/("round415" if seed in SECTIONS else "round414")/"labels"
            if json.loads((folder/(name+".json")).read_text())["seed"]!=seed:
                raise ValueError("Unmatched traffic label")
            with gzip.open(folder/(name+".jsonl.gz"))as f:
                labels={q["frame"]:q for q in map(json.loads,f)}
            for i in rows:
                q=labels[m[i,1]]
                if abs(q["speed"]-m[i,2])>1.e-6 or abs(q["raw"]-x[i,1])>1.e-6:
                    raise ValueError("Misaligned range measurement")
                pair=bounds(q)
                if pair is not None:
                    low,high=pair
                    if abs(low-m[i,5])>1e-6 or high<low:
                        raise ValueError("Invalid clearance interval")
                    upper[i]=high
                    measured[i]=True
    tentative=m[:,2]+.2*np.array([pedal_acceleration(v,t)for v,t in m[:,2:4]])
    certified=measured&((tentative<=m[:,5]) | (tentative>upper))
    np.savez_compressed(out/"interval.npz",x=x,meta=m,confirmed=certified,upper=upper,measured=measured)
    report=dict(sha=hashlib.sha256(archive.read_bytes()).hexdigest(),n=len(m),
                known=int(certified.sum()),unseen=int(sum(~measured)),
                ambiguous=int(sum(measured&~certified)),shortfall=int(sum(tentative>upper)))
    (out/"censoring.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","archive","out"):
        p.add_argument(k,type=Path)
    build(**vars(p.parse_args()))
