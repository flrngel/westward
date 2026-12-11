"""Check whether learned D1 choices improve travel beyond both original and untrained proposal rollouts."""
import argparse,json
from pathlib import Path
from grade_short_pass_drives import one,window_receipt
from teacher_queue_returns import sha

SEEDS=(367021,439031)
FILE="early-lane-preference.safetensors"


def read(root,seed,name,path):
    video=root/str(seed)/(name+".mp4");receipt=window_receipt(video);result=one(video,path,seed,160)
    if receipt["decisionInputSchema"]!="road":raise ValueError("Changed original D1 input outside prospective lanes")
    return video,receipt,result


def compare(a,b,same):
    pa,ra,_=a;pb,rb,_=b
    if any(ra[k]!=rb[k] for k in ("routeIndex","trafficDensity","controlHz","instrumentHz","cameraRuntime","detectorRevision","roadSurfaceRevision")):raise ValueError("Different physical camera drive")
    gains=[];first=None;offered=False
    with pa.with_suffix(".jsonl").open() as left,pb.with_suffix(".jsonl").open() as right:
        for k,(l,r) in enumerate(zip(left,right,strict=True)):
            u,v=json.loads(l),json.loads(r);frame=k*12
            if u["observationFrame"]!=frame or v["observationFrame"]!=frame:raise ValueError("Unaligned recordings")
            if first is None:
                for key in ("samples","inputSHA256"):
                    if u[key]!=v[key]:raise ValueError(f"Different physical source at {frame}")
                d,e=u['decisionInterval'],v['decisionInterval'];mu=u["modelInput"]["feasiblePaths"];mv=v["modelInput"]["feasiblePaths"]
                if same and any(u[key]!=v[key] for key in ("modelViewSHA256","modelQuery","modelInput")):raise ValueError("Different inputs for the learned and untrained head")
                if not same and any(n not in mu and "observedTraffic" in q for n,q in mv.items()):offered=True
                if d["maneuver"]!=e["maneuver"] or u["command"]!=v["command"]:
                    if (d["maneuver"]==e["maneuver"] or not (d["modelCalled"] or e["modelCalled"]) or
                       (same and not any("observedTraffic" in z for z in mv.values())) or (not same and not offered)):
                        raise ValueError("First physical divergence is not attributed to a D1 choice")
                    first=dict(frame=frame,previous=d["maneuver"],learned=e["maneuver"],rawCamera=u["inputSHA256"])
            if frame+12 in (7200,9600):gains.append(u["operator"]["remainingM"]-v["operator"]["remainingM"])
    return dict(first=first,gainsM=gains)


def run(root,original,plain,learned):
    def parent(p):return {f.name:sha(f) for f in p.glob("*.safetensors") if f.name!=FILE}
    if (parent(original)!=parent(plain) or parent(plain)!=parent(learned) or (original/FILE).exists() or sha(plain/FILE)==sha(learned/FILE)):
        raise ValueError("Different base or identical trained head")
    from safetensors.numpy import load_file
    import numpy as np
    ps,ls=(load_file(str(p/FILE)) for p in (plain,learned))
    if set(ps)!=set(ls) or np.any(ps["beta"]) or not np.any(ls["beta"]) or any(not np.array_equal(ps[n],ls[n]) for n in ps if n!="beta"):raise ValueError("Unmatched training ablation")
    result=dict(passed=False,trials=[])
    for s in SEEDS:
        a,b,c=(read(root,s,name,path) for name,path in (("original",original),("untrained",plain),("candidate",learned)))
        result["trials"].append(dict(seed=s,original=a[2],untrained=b[2],candidate=c[2],againstOriginal=compare(a,c,False),againstUntrained=compare(b,c,True)))
    trials=result["trials"]
    safe=all(t[n]["fullWindow"] and t[n]["safe"] for t in trials for n in ("original","untrained","candidate"))
    def wins(key,target):
        return all(len(t[key]["gainsM"])==2 and min(t[key]["gainsM"])>=-10 for t in trials) and any(t[key]["first"] and min(t[key]["gainsM"])>=target for t in trials)
    result["passed"]=safe and wins("againstOriginal",50) and wins("againstUntrained",10)
    (root/"comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False));print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","original","plain","learned"):p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
