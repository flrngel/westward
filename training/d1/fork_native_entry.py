"""Extract a verified completed training prefix and grade a single D1 counterfactual intervention."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile
from measure_native_pass import images
from demonstration_seeds import splits


def prepare(source,case,out):
    q=json.loads(case.read_text());seed=q["input"]["seed"];fr=q["input"]["frame"];end=fr+120*60
    if seed not in splits(True)["train"]:raise ValueError("Use independent training traffic")
    out.mkdir(parents=True,exist_ok=True);prefix=out/"original";g=images(source.with_suffix(".inputs.zip"))
    first=target=last=None;ref=[];red=off=0
    with source.with_suffix(".jsonl").open() as raw,prefix.with_suffix(".jsonl").open("w") as log,ZipFile(prefix.with_suffix(".inputs.zip"),"w") as z:
        for l in raw:
            if not l.endswith("\n"):break
            r=json.loads(l);f=r["observationFrame"];op=r["operator"]
            if op["trafficSeed"]!=seed or op["trafficDensity"]!="moderate":raise ValueError("Wrong native student source")
            if first is None:first=r
            if f<=fr:
                name,jpeg=next(g)
                if name!=f"{f:07d}.jpg" or r["inputSHA256"]!=hashlib.sha256(jpeg).hexdigest():raise ValueError("Changed recorded camera")
                z.writestr(name,jpeg);log.write(l)
            if f==fr:
                target=r
                if r["modelViewSHA256"]!=q["input"]["pixels"]:raise ValueError("Changed fork image")
            if fr<=f<end:
                if op["disabled"] or op["motion"]!="road":off+=1
                red+=sum(a["aspect"]=="red" for a in op.get("signalCrossings",[]))
                if f+12 in (fr+3600,end):ref.append(dict(frame=f+12,remainingM=op["remainingM"],odometerM=op["odometerM"]))
            if f+12>=end:last=op;break
    if target and (not target["decisionInterval"]["modelCalled"] or q.get("alternative","proceed") not in target["modelInput"]["feasiblePaths"]):raise ValueError("First native decision lacks the requested alternative")
    if len(ref)!=2 or first["observationFrame"]!=0 or last is None or not target:raise ValueError("Wait for the full two-minute native reference")
    receipt=source.with_suffix(".result.json")
    schema=json.loads(receipt.read_text()).get("decisionInputSchema") if receipt.is_file() else "road"
    if schema not in ("road","road-lane-horizon"):raise ValueError("Unsupported original decision schema")
    base=dict(seed=seed,startFrame=0,routeStartM=0,decisionInputSchema=schema,partialTrainingPrefix=True,observedThroughFrame=fr)
    prefix.with_suffix(".result.json").write_text(json.dumps(base))
    orig=dict(seed=seed,frame=fr,reference=ref,red=red,offFrames=off,contacts=last["contacts"]["contacts"],collisions=last["collisions"],peopleHit=last["contacts"]["peopleHit"],
              chosen=target["decisionInterval"]["maneuver"],source=source.name,cam=target["inputSHA256"],pixels=target["modelViewSHA256"],sourceRevision=target["revision"])
    (out/"reference.json").write_text(json.dumps(orig,indent=2));print(seed,fr,ref,flush=True)


def grade(case,out):
    a=json.loads((out/"reference.json").read_text());q=json.loads(case.read_text());alternative=q.get("alternative","proceed");src=out/"stay";r=json.loads(src.with_suffix(".result.json").read_text());fr=a["frame"];rows=[]
    with src.with_suffix(".jsonl").open() as data:
        for l in data:rows.append(json.loads(l))
    if (r["seed"]!=a["seed"] or r["startFrame"]!=fr or not r["exactCounterfactual"] or r["initialAlternative"]!=alternative or
            rows[0]["inputSHA256"]!=a["cam"] or rows[0]["modelViewSHA256"]!=a["pixels"] or r["policyRevision"]!=a["sourceRevision"]):raise ValueError("Different native start or checkpoint")
    if q["input"]["frame"]!=fr or q["input"]["pixels"]!=a["pixels"] or q["input"]["seed"]!=a["seed"]:
        raise ValueError("Different registered training case")
    first=rows[0]["decisionInterval"]
    if (not first["modelCalled"] or first["authority"]!="experiment" or first["maneuver"]!=alternative
            or (a["chosen"]!=q["expected"] if "expected" in q else a["chosen"] not in ("change_right","change_left"))):
        raise ValueError("Wrong measured alternative")
    # The forced intent may be held over several 0.2s controller updates.
    # The next newly committed intent must return control to the model or guard.
    if any((v["decisionInterval"]["authority"]=="experiment")!=(v["decisionInterval"]["sequence"]==first["sequence"])
           for v in rows):raise ValueError("Intervention outside the first intent")
    if any(v["observationFrame"]!=fr+12*i or v["operator"]["frame"]!=fr+12*(i+1) for i,v in enumerate(rows)):
        raise ValueError("Discontinuous native evidence")
    actual={v["operator"]["frame"]:v for v in rows};t=[]
    for ref in a["reference"]:
        row=actual[ref["frame"]];t.append(ref["remainingM"]-row["operator"]["remainingM"])
    red=sum(v["aspect"]=="red" for row in rows for v in row["operator"].get("signalCrossings",[]))
    clean=not any(v["operator"]["motion"]!="road" or v["operator"]["disabled"] or v["operator"]["collisions"] or v["operator"]["contacts"]["contacts"] or v["operator"]["contacts"]["peopleHit"] for v in rows) and not red
    grade=dict(original=a,alternative=alternative,alternativeGainM=t,cleanAlternative=clean,cleanReference=not any(a[k] for k in ("red","offFrames","contacts","collisions","peopleHit")),
        decisions=sum(v["decisionInterval"]["modelCalled"] for v in rows),elapsedSeconds=(rows[-1]["operator"]["frame"]-fr)/60)
    (out/"grade.json").write_text(json.dumps(grade,indent=2));print(grade,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("case",type=Path);p.add_argument("out",type=Path);p.add_argument("--grade",action="store_true");a=p.parse_args()
    if a.grade:grade(a.case,a.out)
    else:prepare(a.source,a.case,a.out)
