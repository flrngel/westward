"""Find actual instructor motion on the geometry of a forward candidate withheld by the vision planner."""
import argparse,gzip,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np

SEEDS=(8421,11003,152003,152009,17389,29443)
def run(root,source,out):
    hits=[];counts={}
    for seed in SEEDS:
        p=root/str(seed);rc=json.loads((p/"complete.json").read_text());tr=json.loads((source/f"{seed}-browser-receipt.json").read_text())
        if rc["source"]!=tr["sourceTapeSHA256"]:raise ValueError("Unrelated physical tape")
        clean=bool(tr["reachedGoal"] and not tr["incident"] and not any(tr["actualEnd"][4:]))
        counts[seed]=dict(cleanSource=clean);c=Counter()
        if not clean:continue
        with gzip.open(p/"camera-choices.jsonl.gz","rt") as a,gzip.open(p/"teacher-motion.jsonl.gz","rt")as b:
            for al,bl in zip(a,b,strict=True):
                r,y=json.loads(al),json.loads(bl);s=r["state"];sc=r["scene"];o=r["observation"];v=o["vehicle"];fr=r["frame"]
                if fr!=y["frame"] or r["pixels"]!=y["pixels"]:raise ValueError("Unmatched native camera and episode")
                c["seen"]+=1
                if list(s["feasiblePaths"])!=["yield"] or r["changing"]:continue
                c["soleWait"]+=1;arc=np.asarray(y["arc"]);plans=[z for z in sc["plans"] if z["name"] in ("proceed","approach_stop","approach_crosswalk","approach_junction") and z["reason"]]
                if len(plans)!=1 or len(arc)<15 or arc[-1,1]<4:continue
                q=plans[0];xy=np.array(q["path"]);good=(np.diff(xy[:,1])>0).all()
                if not good or arc[-1,1]>xy[-1,1] or min(arc[:,1])<0:continue
                off=float(max(abs(arc[:,0]-np.interp(arc[:,1],xy[:,1],xy[:,0]))))
                if off>.4:continue
                label=s["road"];signal=o["vision"]["signal"];cf=q["conflict"]
                act=next((t for t in sc["actors"] if cf and cf.get("actor")==t["id"]),None)
                relevant=None if not act else dict(kind=act["kind"],relation=act["relation"],track=act["id"],at=act["at"],views=act["views"],ageS=act["ageS"],forecast=act["forecast"],footprint=act["footprint"])
                hits.append(dict(seed=seed,frame=fr,station=o["routeEstimate"]["stationM"],startMps=v["wheelSpeedMps"],travel=arc[-1,1],deviation=off,aspect=signal["aspect"],stopBar=signal.get("stopLineM"),reason=q["reason"],plan=q["name"],constraint=label["constraint"],actor=relevant,camera=r["pixels"]))
                c["sameObservedPath"]+=1
        counts[seed].update(c)
    by=Counter(z["reason"] for z in hits)
    rep=dict(counts=counts,distinctReasons=[dict(reason=k,exposures=v,traffic=len({z["seed"]for z in hits if z["reason"]==k}),locations=len({int(z["station"]//250)for z in hits if z["reason"]==k}),fromRest=sum(z["startMps"]<1.5 for z in hits if z["reason"]==k)) for k,v in by.most_common()])
    out.mkdir(exist_ok=True,parents=True);(out/"report.json").write_text(json.dumps(rep,indent=2));(out/"exposures.jsonl").write_text("".join(json.dumps(z,allow_nan=False)+"\n" for z in hits));print(rep)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","source","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
