"""Compare two unassisted departures through the actual earliest downstream lane decision."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from compare_commute import sha
from grade_short_pass_drives import identity, one, window_receipt


def compare(baseline,candidate,checkpoint,out,seed,seconds=150):
    a,b=map(window_receipt,(baseline,candidate))
    if seed==61583 or a["seed"]!=seed or b["seed"]!=seed or a["decisionInputSchema"]!="road" or b["decisionInputSchema"]!="road-lane-horizon":
        raise ValueError("Expected an unscored original and horizon departure")
    for key in ("routeIndex","trafficDensity","controlHz","instrumentHz","detectorRevision","roadSurfaceRevision","cameraRuntime","policyRevision"):
        if a[key]!=b[key]:
            raise ValueError("Unmatched departure "+key)
    if a["policyRevision"]!=identity(checkpoint):
        raise ValueError("Unexpected checkpoint")
    actual=one(candidate,checkpoint,seed,seconds)
    gains=[];first=None;bad=False;cases=0;length=0
    with baseline.with_suffix(".jsonl").open() as raw,candidate.with_suffix(".jsonl").open() as modified,ZipFile(baseline.with_suffix(".inputs.zip")) as photos:
        for j,(u,v) in enumerate(zip(raw,modified)):
            left,right=map(json.loads,(u,v));f=12*j
            if f!=left["observationFrame"] or f!=right["observationFrame"] or left["operator"]["frame"]!=f+12 or left["revision"]!=a["policyRevision"]:
                raise ValueError("Non-contiguous camera or control clock")
            if sha(photos.read(f"{f:07d}.jpg"))!=left["inputSHA256"]:
                raise ValueError("Damaged reference camera at "+str(f))
            op=left["operator"];d=left["decisionInterval"];menu=left["modelInput"]["feasiblePaths"]
            if d["authority"] not in ("model","guard") or (d["authority"]=="guard" and list(menu)!=["yield"]) or any(op["actualCommand"][k]!=z for k,z in left["command"].items()):
                raise ValueError("Unexpected reference control")
            bad |= bool(op["disabled"] or op["collisions"] or op["contacts"]["contacts"] or op["contacts"]["peopleHit"] or op["motion"]!="road" or any(e["aspect"]=="red" for e in op.get("signalCrossings",[])))
            bmenu=right["modelInput"]["feasiblePaths"]
            if first is None:
                if (left["inputSHA256"]!=right["inputSHA256"] or left["samples"]!=right["samples"] or
                    list(menu)!=list(bmenu) or left["modelViewSHA256"]!=right["modelViewSHA256"]):
                    raise ValueError("The physical or rendered model input diverged before the changed chosen maneuver at "+str(f))
                if any("passingLane" in p for p in bmenu.values()):cases+=1
                if left["command"]!=right["command"] or d["maneuver"]!=right["decisionInterval"]["maneuver"]:
                    if not cases or not any("passingLane" in p for p in bmenu.values()) or not right["decisionInterval"]["modelCalled"]:
                        raise ValueError("Unattributed initial change")
                    first=dict(frame=f,original=d["maneuver"],candidate=right["decisionInterval"]["maneuver"],camera=right["inputSHA256"])
            if f+12 in (60*(seconds-30),60*seconds):
                gains.append(op["remainingM"]-right["operator"]["remainingM"])
            length+=1
    passed=bool(first and len(gains)==2 and min(gains)>=50 and not bad and actual["safe"] and actual["fullWindow"] and length==5*seconds)
    report=dict(passed=passed,seed=seed,firstDifferentDecision=first,pairedRouteGainM=gains,referenceIncident=bad,candidate=actual)
    out.write_text(json.dumps(report,indent=2));print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("baseline","candidate","checkpoint","out"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True);compare(**vars(p.parse_args()))
