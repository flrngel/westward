"""Check matched physical D1 drives after calibrating the training target distribution."""
import argparse,json
from pathlib import Path

def pair(root):
    files=[root/(k+".result.json")for k in ("reference","candidate")];rc=[json.loads(f.read_text())for f in files]
    for k in ("seed","routeIndex","routeStartM","startFrame","branchedFrom","decisionInputSchema","cameraRuntime","controlHz","trafficDensity","controlTicks"):
        if rc[0][k]!=rc[1][k]:raise ValueError("Different paired physical settings: "+k)
    if rc[0]["seed"]==61583 or rc[0]["startFrame"] or rc[0]["branchedFrom"] or rc[0]["policyRevision"]==rc[1]["policyRevision"]:raise ValueError("Unmatched independent policies")
    vote=None;effect=None;clean=[True,True]
    with (root/"reference.jsonl").open()as a,(root/"candidate.jsonl").open()as b:
        for i,(l,r)in enumerate(zip(a,b,strict=True)):
            u,v=json.loads(l),json.loads(r);fr=i*12
            for j,q in enumerate((u,v)):
                op=q["operator"];c=op["contacts"];di=q["decisionInterval"]
                if q["observationFrame"]!=fr or op["frame"]!=fr+12:raise ValueError("Skipped control")
                clean[j]&=bool(di["authority"]in ("model","guard") and op["motion"]=="road" and not (op["disabled"] or op["collisions"] or c["contacts"] or c["peopleHit"]or any(t["aspect"]=="red" for t in op.get("signalCrossings",[]))))
            if effect is None:
                if u["inputSHA256"]!=v["inputSHA256"] or u["samples"]!=v["samples"]:raise ValueError("Changed inputs before first different physical command")
                du,dv=u["decisionInterval"],v["decisionInterval"]
                if vote is None and du["maneuver"]!=dv["maneuver"]:
                    if not (du["modelCalled"]and dv["modelCalled"]and du["authority"]==dv["authority"]=="model" and all(u[k]==v[k] for k in ("modelViewSHA256","modelQuery","modelInput"))):raise ValueError("First maneuver change was not a matched D1 vote")
                    vote=dict(frame=fr,sha=u["inputSHA256"],original=du["maneuver"],trained=dv["maneuver"])
                if u["command"]!=v["command"]:
                    if vote is None:raise ValueError("Unattributed command")
                    effect=fr
    return dict(seed=rc[0]["seed"],seconds=(fr+12)/60,gainM=u["operator"]["remainingM"]-v["operator"]["remainingM"],clean=clean,firstVote=vote,firstChangedActuation=effect)

def run(root):
    results=[pair(root/str(seed)) for seed in (439031,481091)]
    passed=all(all(r["clean"])and r["gainM"]>=-10 for r in results)and any(r["firstVote"]and r["gainM"]>=15 for r in results)
    q=dict(passed=bool(passed),pairs=results);(root/"comparison.json").write_text(json.dumps(q,indent=2));print(q)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);run(**vars(p.parse_args()))
