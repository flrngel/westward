"""Compare two native D1 policies on the same independent full-physics initial commutes."""
import argparse,hashlib,json
from pathlib import Path
from compare_commute import audit
from collect_opportunity_windows import SHORT


def window_receipt(path):
    """A directly recorded window has no outer episode-session or worker-footprint record."""
    row=json.loads(path.with_suffix(".result.json").read_text())
    if (row["startFrame"] or row["routeStartM"] or row["branchedFrom"] or row["initialAlternative"]
            or row["paused"] or row.get("stopOnStall", False) or row["reason"] not in
            ("Evaluation window complete","episode time limit","Nike entrance reached")
            or row["final"]["frame"]<=0):
        raise ValueError("Expected an uninterrupted native drive from frame zero")
    if "stopOnStall" not in row and row["reason"]!="Evaluation window complete":
        raise ValueError("Legacy recording did not reach the prescribed uninterrupted window")
    return row


def identity(ck):
    h=hashlib.sha256()
    for f in sorted(ck.glob("*.safetensors")):
        with f.open("rb") as r:h.update(hashlib.file_digest(r,"sha256").digest())
    return h.hexdigest()


def one(p,ck,seed,seconds):
    r=window_receipt(p);report={};origin=None;first=None;rows=0
    if (r["startFrame"]!=0 or r["seed"]!=seed or r["routeIndex"]!=2 or r["trafficDensity"]!="moderate" or r["policyRevision"]!=identity(ck)
            or r.get("initialAlternative") or r.get("branchedFrom") or r["controlHz"]!=5 or r["instrumentHz"]!=60):raise ValueError("Wrong run settings")
    for row in audit(p,r,None,report,direct_window=True):
        tick=row["decisionInterval"];op=row["operator"]
        if origin is None:origin=(row["inputSHA256"],row["samples"][0])
        if tick["authority"]=="guard" and list(row["modelInput"]["feasiblePaths"])!=["yield"]:raise ValueError("Discretionary guard")
        if any(op["actualCommand"][k]!=v for k,v in row["command"].items()):raise ValueError("Actuator mismatch")
        if tick["modelCalled"] and first is None and any(n in row["modelInput"]["feasiblePaths"] for n in ("change_right","change_left")):
            first=dict(frame=row["observationFrame"],maneuver=tick["maneuver"])
        rows+=1
    end=report["final"];safe=(end["modelCalls"]>0 and not r["final"]["disabled"] and report["offRoadSeconds"]==0 and
                all(end[k]==0 for k in ("peopleHit","redCrossings","contacts","collisions")))
    return dict(referenceOrigin=origin,rows=rows,firstOffer=first,metres=end["odometerM"],simSeconds=end["seconds"],safe=bool(safe),
                fullWindow=abs(end["seconds"]-seconds)<=.21,revision=r["policyRevision"])


def run(root,ref,learned,seconds):
    trials=[];rr=[SHORT["validation"][0],SHORT["test"][0]]
    for s in rr:
        a=one(root/str(s)/"reference.mp4",ref,s,seconds);b=one(root/str(s)/"candidate.mp4",learned,s,seconds)
        if a["referenceOrigin"]!=b["referenceOrigin"]:raise ValueError("Different initial camera or bus")
        trials.append(dict(seed=s,reference=a,candidate=b,gainM=b["metres"]-a["metres"]))
    good=all(q[arm]["safe"] and q[arm]["fullWindow"] for q in trials for arm in ("reference","candidate"))
    good=good and min(q["gainM"] for q in trials)>=-20 and sum(q["gainM"] for q in trials)>=20
    rep=dict(passed=good,trials=trials);(root/"comparison.json").write_text(json.dumps(rep,indent=2,allow_nan=False));print(rep,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","ref","learned"):p.add_argument(k,type=Path)
    p.add_argument("--seconds",type=int,default=160);run(**vars(p.parse_args()))
