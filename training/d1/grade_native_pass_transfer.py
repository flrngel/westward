"""Verify local pass-weight transfer in two unassisted physically matched urban drives."""
import argparse,json
from pathlib import Path
from grade_short_pass_drives import one,window_receipt,identity
from drivers.local_vision.lane_decisions import FILE
from teacher_queue_returns import sha

SEEDS=(367021,439031)


def run(root,base,candidate,head_file=FILE):
    def parents(p):return {f.name:sha(f) for f in p.glob("*.safetensors") if f.name!=head_file}
    if not (candidate/head_file).is_file() or parents(base)!=parents(candidate) or identity(base)==identity(candidate):raise ValueError("Expected a distinct pass head on the original D1")
    report=dict(passed=False,trials=[])
    for seed in SEEDS:
        originals={}
        for tag,ck in (("reference",base),("candidate",candidate)):
            p=root/str(seed)/(tag+".mp4");r=window_receipt(p);z=one(p,ck,seed,160)
            if r["decisionInputSchema"]!=("road" if head_file=="lane-return-regions.safetensors" else "road-lane-horizon"):raise ValueError("Different native passing context")
            originals[tag]=(p,r,z)
        a,ra,ma=originals["reference"];b,rb,mb=originals["candidate"]
        for k in ("routeIndex","trafficDensity","controlHz","instrumentHz","cameraRuntime","detectorRevision","roadSurfaceRevision"):
            if ra[k]!=rb[k]:raise ValueError("Different native comparison environment")
        first=None;gain=[];rows=0
        with a.with_suffix(".jsonl").open() as x,b.with_suffix(".jsonl").open() as y:
            for l,m in zip(x,y,strict=True):
                u,v=json.loads(l),json.loads(m);frame=u["observationFrame"]
                if frame!=12*rows or frame!=v["observationFrame"]:raise ValueError("Unmatched control ticks")
                if first is None:
                    for key in ("samples","inputSHA256","modelViewSHA256","modelInput","modelQuery"):
                        if u[key]!=v[key]:raise ValueError("Different source input before model choice: "+key+" at "+str(frame))
                    d,e=u["decisionInterval"],v["decisionInterval"]
                    if u["command"]!=v["command"] or d["maneuver"]!=e["maneuver"]:
                        if head_file=="lane-return-regions.safetensors":
                            qualified=bool(u["onboardPassGeometry"]==v["onboardPassGeometry"] and d["maneuver"] in u["onboardPassGeometry"] and e["maneuver"] in ("proceed","follow","slow_for_traffic"))
                        else:qualified=any("passingLane" in a for a in u["modelInput"]["feasiblePaths"].values())
                        if not d["modelCalled"] or not e["modelCalled"] or d["maneuver"]==e["maneuver"] or not qualified:
                            raise ValueError("Unattributed first change")
                        first=dict(frame=frame,original=d["maneuver"],learned=e["maneuver"],photograph=u["inputSHA256"])
                if frame+12 in (7200,9600):gain.append(u["operator"]["remainingM"]-v["operator"]["remainingM"])
                rows+=1
        report["trials"].append(dict(seed=seed,first=first,gainsM=gain,reference=ma,candidate=mb))
    q=report["trials"]
    report["passed"]=(all(t[a]["safe"] and t[a]["fullWindow"] for t in q for a in ("reference","candidate"))
       and all(len(t["gainsM"])==2 and min(t["gainsM"])>=-10 for t in q)
       and any(t["first"] and min(t["gainsM"])>=50 for t in q))
    (root/"comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","base","candidate"):p.add_argument(k,type=Path)
    p.add_argument("--head-file",choices=(FILE,"pass-preference.safetensors","lane-return-regions.safetensors"),default=FILE)
    run(**vars(p.parse_args()))
