"""Verify an actual native D1 continuation from the same camera frame as the old abort."""
import argparse,json
from pathlib import Path
def run(base,candidate,out):
    a,b=[json.loads(p.with_suffix(".result.json").read_text()) for p in (base,candidate)]
    if (a["decisionInputSchema"]!="road-checked-return" or b["decisionInputSchema"]!="road-registered-return" or
        any(a[k]!=b[k] for k in ("seed","startFrame","routeStartM","branchedFrom","routeIndex","cameraRuntime","controlHz","instrumentHz","trafficDensity","policyRevision"))
        or b["seed"]==61583 or b["branchedFrom"] or b["startFrame"]):raise ValueError("Different underlying model or driving circumstances")
    first=None;safe=[True,True];offer=None
    with base.with_suffix(".jsonl").open()as x,candidate.with_suffix(".jsonl").open()as y:
        for i,(al,bl) in enumerate(zip(x,y,strict=True)):
            r,s=json.loads(al),json.loads(bl);f=i*12
            for j,q in enumerate((r,s)):
                op=q["operator"];d=q["decisionInterval"];c=op["contacts"]
                if q["observationFrame"]!=f or op["frame"]!=f+12:raise ValueError("Discontinuous native drive")
                safe[j]&=bool(op["motion"]=="road" and not (op["collisions"] or c["contacts"] or c["peopleHit"] or op["disabled"] or any(k["aspect"]=="red" for k in op.get("signalCrossings",()))) and d["authority"] in ("guard","model"))
            if first is None:
                if r["inputSHA256"]!=s["inputSHA256"] or r["samples"]!=s["samples"]:raise ValueError("Changed camera or IMU before the new decision")
                if offer is None and r["modelInput"]["feasiblePaths"].keys()!=s["modelInput"]["feasiblePaths"].keys():
                    offer=dict(frame=f,original=list(r["modelInput"]["feasiblePaths"]),candidate=list(s["modelInput"]["feasiblePaths"]))
                if r["command"]!=s["command"]:
                    d=s["decisionInterval"]
                    if not offer or d["authority"]!="model" or d["maneuver"] not in s["modelInput"]["feasiblePaths"]:raise ValueError("Unattributed continuation")
                    first=dict(frame=f,prior=r["decisionInterval"]["maneuver"],after=d["maneuver"],sharedCamera=r["inputSHA256"],offer=offer)
    gain=r["operator"]["remainingM"]-s["operator"]["remainingM"]
    rep=dict(passed=bool(first and all(safe) and gain>=60),gainM=gain,clean=safe,firstChangedAction=first,seconds=(f+12)/60)
    out.write_text(json.dumps(rep,indent=2));print(rep)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","candidate","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
