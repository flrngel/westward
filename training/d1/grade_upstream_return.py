"""Trace a checked return to a voluntary D1 vote and measure the ensuing real progress."""
import argparse,json
from pathlib import Path
def run(reference,candidate,out):
    ra,rb=[json.loads(p.with_suffix(".result.json").read_text()) for p in (reference,candidate)]
    for k in ("seed","startFrame","branchedFrom","routeStartM","routeIndex","cameraRuntime","controlHz","instrumentHz","trafficDensity","policyRevision"):
        if ra[k]!=rb[k]:raise ValueError("Unmatched original / checked drive "+k)
    if rb["seed"]==61583 or rb["startFrame"] or rb["branchedFrom"] or rb["routeStartM"] or ra["decisionInputSchema"]!="road" or rb["decisionInputSchema"]!="road-checked-return":raise ValueError("Expected independent original camera pair")
    offers=[];vote=None;different=None;matched=0;safety=[True,True];common=True
    with reference.with_suffix(".jsonl").open()as a,candidate.with_suffix(".jsonl").open()as b:
        for i,(x,z) in enumerate(zip(a,b,strict=True)):
            u,v=json.loads(x),json.loads(z);f=i*12
            for j,row in enumerate((u,v)):
                op=row["operator"];c=op["contacts"];dec=row["decisionInterval"]
                if row["observationFrame"]!=f or op["frame"]!=f+12:raise ValueError("Incomplete drive")
                safety[j]&=bool(op["motion"]=="road" and not (op["disabled"] or c["contacts"] or c["peopleHit"] or op["collisions"] or any(s["aspect"]=="red"for s in op.get("signalCrossings",()))) and dec["authority"]in ("model","guard"))
            eligible={p["name"]:p for p in v["roadScene"]["plans"] if p["allowed"] and "upstreamReturnBarM"in p}
            if not offers:
                fields=["inputSHA256","samples"]
                if any(u[k]!=v[k]for k in fields):raise ValueError("Unmatched sensor observations before a checked return")
                if not eligible and (u["command"]!=v["command"] or u["decisionInterval"]!=v["decisionInterval"]):raise ValueError("Independent control changed before a return option")
                matched+=1
            if eligible:
                offers.append(f);d=v["decisionInterval"];n=d["maneuver"]
                if d["modelCalled"] and n in eligible and vote is None:
                    it=eligible[n];s=v["roadScene"]["signal"]
                    if d["authority"]!="model" or s["aspect"]!="green" or s["observed"]!="green" or it["targetMps"]>1.2501 or v["answers"]["maneuver"]["choice"]!=n:raise ValueError("Unverified voluntary selection")
                    vote=dict(frame=f,name=n,probability=v["answers"]["maneuver"]["probabilities"][n],barM=it["upstreamReturnBarM"],sharedCamera=u["inputSHA256"]==v["inputSHA256"],sameBus=u["samples"]==v["samples"])
            if different is None and u["command"]!=v["command"]:different=f
            if vote is None and different is not None:common=False
    gain=u["operator"]["remainingM"]-v["operator"]["remainingM"]
    q=dict(passed=bool(all(safety) and vote and vote["sharedCamera"] and vote["sameBus"] and common and different is not None and different>=vote["frame"] and gain>=60),progressGainM=gain,safe=safety,firstOffer=offers[0] if offers else None,matchedTicks=matched,firstVote=vote,firstAppliedChange=different,offerTicks=len(offers),seconds=(f+12)/60)
    out.write_text(json.dumps(q,indent=2));print(q)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("reference","candidate","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
