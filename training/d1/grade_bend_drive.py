"""Grade an uninterrupted native pair after rechecking a learned curvature estimate."""
import argparse,json
from pathlib import Path
def run(root,queue=False):
    receipt=[json.loads((root/(n+".result.json")).read_text())for n in ("reference","candidate")]
    for k in ("seed","routeIndex","routeStartM","startFrame","branchedFrom","decisionInputSchema","controlHz","cameraRuntime","trafficDensity"):
        if receipt[0][k]!=receipt[1][k]:raise ValueError("Changed native conditions")
    if (receipt[0]["seed"]==61583 or receipt[0]["branchedFrom"] or receipt[0]["startFrame"] or receipt[0]["policyRevision"]==receipt[1]["policyRevision"]):raise ValueError("Unmatched physical policies")
    safe=[True,True];times=[None,None];start=[None,None];opps=chosen=0;first=first_effect=None
    with (root/"reference.jsonl").open()as a,(root/"candidate.jsonl").open()as b:
        for i,(al,bl)in enumerate(zip(a,b,strict=True)):
            u,v=json.loads(al),json.loads(bl);fr=i*12
            for j,row in enumerate((u,v)):
                d=row["decisionInterval"];op=row["operator"];contacts=op["contacts"]
                if row["observationFrame"]!=fr or op["frame"]!=fr+12:raise ValueError("Missing physical control")
                if start[j] is None:start[j]=op["odometerM"]
                if op["odometerM"]-start[j]>=300 and times[j] is None:times[j]=(fr+12)/60
                safe[j]&=bool(d["authority"]in ("model","guard") and op["motion"]=="road" and not (op["disabled"] or op["collisions"] or contacts["contacts"] or contacts["peopleHit"] or any(s["aspect"]=="red"for s in op.get("signalCrossings",[]))))
            changed=next((p for p in v['roadScene']['plans'] if ("queueLeadFloorMps" if queue else "originalBendMps") in p),None)
            if changed:
                opps+=1;chosen+=int(v["decisionInterval"]["authority"]=="model" and v["decisionInterval"]["maneuver"]=="proceed")
                if first is None:first=fr
            if first_effect is None:
                if u["inputSHA256"]!=v["inputSHA256"] or u["samples"]!=v["samples"]:raise ValueError("Camera/IMU differ before physical action")
                if u["command"]!=v["command"]:
                    if first is None:raise ValueError("Unattributed change before a learned proposal")
                    first_effect=dict(frame=fr,firstExposed=first,sharedCamera=u["inputSHA256"],fromChoice=u["decisionInterval"]["maneuver"],toChoice=v["decisionInterval"]["maneuver"])
    gain=u["operator"]["remainingM"]-v["operator"]["remainingM"];earlier=None if None in times else times[0]-times[1]
    rep=dict(passed=bool(all(safe) and chosen and first_effect and gain>=5 and (earlier is None or earlier>=-1.0)),opportunities=opps,voluntaryForwardTicks=chosen,firstControlDifference=first_effect,secondsTo300m=times,secondsSavedAt300m=earlier,finalGainM=gain,clean=safe,seconds=(fr+12)/60)
    (root/"comparison.json").write_text(json.dumps(rep,indent=2));print(rep)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--queue",action="store_true");run(**vars(p.parse_args()))
