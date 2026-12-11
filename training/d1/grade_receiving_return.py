"""Confirm the new upstream trajectory was chosen by native D1 on a shared exposure."""
import argparse,json
from pathlib import Path


def grade(parent,child):
    a,b=[json.loads(p.with_suffix(".result.json").read_text())for p in (parent,child)]
    if (a["seed"]==61583 or a["policyRevision"]==b["policyRevision"]
            or a["decisionInputSchema"]!="road-registered-return"
            or any(a[k]!=b[k] for k in ("seed","trafficDensity","routeIndex","routeStartM","decisionInputSchema",
                                         "controlHz","instrumentHz","cameraRuntime"))
            or any(q["startFrame"] or q["branchedFrom"] for q in (a,b))):
        raise ValueError("Unpaired return trial")
    clean=[True,True];first=None;end=None;uses=0;aborts=0;reserve=[];gains={}
    with parent.open()as x,child.open()as y:
        for i,line in enumerate(y):
            before,after=json.loads(next(x)),json.loads(line)
            for j,row in enumerate((before,after)):
                op=row["operator"];d=row["decisionInterval"];c=op["contacts"]
                if row["observationFrame"]!=12*i or op["frame"]!=12*(i+1):
                    raise ValueError("Skipped physics")
                clean[j]&=bool(d["authority"] in ("model","guard") and op["motion"]=="road" and
                               all(op["actualCommand"][k]==u for k,u in row["command"].items()) and
                               not (op["collisions"] or op["disabled"] or c["contacts"] or c["peopleHit"] or
                                    any(ev["aspect"]=="red" for ev in op.get("signalCrossings",()))))
            d=after["decisionInterval"]
            p=next(q for q in after["roadScene"]["plans"] if q["name"]==d["maneuver"])
            if first is None:
                if before["samples"]!=after["samples"] or before["inputSHA256"]!=after["inputSHA256"]:
                    raise ValueError("Drift before the rolling choice")
                if before["command"]!=after["command"]:
                    if d["authority"]!="model" or "receiverReserveM" not in p or not d["modelCalled"]:
                        raise ValueError("First intervention is not the model's trained return")
                    first=dict(frame=i*12,camera=after["inputSHA256"],choice=d["maneuver"],
                               probability=after["answers"]["maneuver"]["probabilities"][d["maneuver"]],
                               target=p["targetMps"],rearReserveM=p["receiverReserveM"])
            if "receivingLimitMps" in p:
                if not p["allowed"] or p["conflict"] or d["authority"]!="model":
                    raise ValueError("Unverified motion")
                uses+=1
            if first and end is None:
                st=after["plannerState"]
                if d["maneuver"]=="abort_change":
                    aborts+=1
                    end=dict(frame=i*12,status="aborted")
                elif st["changeFrom"] is None and not st["laneSide"]:
                    end=dict(frame=i*12,status="settled")
                elif "returnBarM" in st:
                    v=after["observation"]["vehicle"]["wheelSpeedMps"]
                    reserve.append(st["returnBarM"]-after["observation"]["routeEstimate"]["stationM"]-3.33-.45*v-v*v/6.8)
            gain=before["operator"]["remainingM"]-after["operator"]["remainingM"]
            if (i+1)%150==0:gains[(i+1)//5]=round(gain,3)
    if i+1!=b["controlTicks"]:
        raise ValueError("Truncated drive")
    return dict(first=first,end=end,uses=uses,minimumEstimatedReserve=min(reserve,default=None),gains=gains,
                clean=clean,seconds=(i+1)/5,gainM=gain,passed=bool(first and end and not aborts and reserve and min(reserve)>=0
                    and all(clean) and i+1==900 and gain>=60))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","child","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    result=grade(a.parent,a.child)
    a.out.write_text(json.dumps(result,indent=2))
    print(result)
