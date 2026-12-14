"""Fit a numerical D1 preference from measured paired journeys without changing the D1 prompt."""
import argparse,json,hashlib,shutil
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from safetensors.numpy import save_file
from drivers.local_vision.passing_cost import features,correction,load,FILE,SCHEMA
from drivers.local_vision.maneuver_features import WEIGHTS
from incumbent_pass_cases import GROUPS,check_arm,sha

HOLD={61583,367021,439031}


def time(arms):
    a,b=arms["stay"],arms["shift"]
    if a["markers"]!=b["markers"]:raise ValueError("Different physical targets")
    ds=[(120. if u is None else u)-(120. if v is None else v) for u,v in zip(a["firstAt"],b["firstAt"],strict=True) if u is not None or v is not None]
    return .7*ds[-1]+.3*ds[-min(2,len(ds))] if ds else None


def cases(archive,bridge,encode=features,route_sections=None):
    groups={};seen=set()
    for group in GROUPS:
        rows=[]
        for line in (archive/(group+".jsonl")).open():
            q=json.loads(line);i=q["input"];s=i["state"];seed=i["seed"]
            # Negative sections are native forks from other policies, with different continuations.
            if seed in HOLD or i["section"]<0:continue
            for n,arm in q["target"]["arms"].items():
                lane=s["feasiblePaths"].get(n,{}).get("passingLane")
                if not lane or "clock" not in arm or not all(arm[k]["valid"] and not arm[k]["incident"] for k in ("keep","shift")):continue
                d=time(arm["clock"])
                if d is not None:rows.append((seed,encode(s,n,lane),d,(i["section"],i["frame"],n),"physical archive"))
        for seed in GROUPS[group]:
            if seed in HOLD:raise ValueError("Evaluation traffic in bridge training")
            p=bridge/str(seed);rc=json.loads((p/"receipt.json").read_text())
            if rc["seed"]!=seed or rc["cases"]!=sha(p/"cases.jsonl") or rc["tape"]!=sha(p/"drive.jsonl.gz"):raise ValueError("Training source changed")
            for l in (p/"cases.jsonl").open():
                a=json.loads(l);n=a["side"];s=a["input"]["state"];lane=s["feasiblePaths"][n]["passingLane"];f=p/f"{a['frame']:07d}-{n}.json";z=json.loads(f.read_text())
                if sha(f)!=a["physical"] or not z["repeated"] or z["frame"]!=a["frame"] or z["seed"]!=seed:raise ValueError("Unmatched journey")
                if not a["valid"] or not all(check_arm(k) for k in z["arms"].values()):continue
                d=time(z["arms"])
                if d is not None:rows.append((seed,encode(s,n,lane),d,(-1,a["frame"],n),"original physical replay"))
        if route_sections is not None:
            from collect_original_lanes import GROUPS as roads,STATIONS
            for seed in roads[group]:
                if seed in HOLD:raise ValueError("Evaluation traffic in sectional training")
                for section in range(len(STATIONS)):
                    directory=route_sections/str(seed)/str(2*section);meta=json.loads((directory/"receipt.json").read_text())
                    if meta["cases"]!=sha(directory/"cases.jsonl") or meta["tape"]!=sha(directory/"drive.jsonl.gz"):raise ValueError("Different original camera placement")
                    for line in (directory/"cases.jsonl").open():
                        v=json.loads(line);n=v["side"];f=v["frame"];p=directory/f"{f:07d}-{n}.json"
                        if sha(p)!=v["physical"] or v["seed"]!=seed or v["section"]!=section*2:raise ValueError("Changed measured pass")
                        q=json.loads(p.read_text());s=v["input"]["state"]
                        if not v["valid"] or not q["repeated"] or q["frame"]!=f or not all(check_arm(a) for a in q["arms"].values()):continue
                        dt=time(q["arms"])
                        if dt is None:continue
                        key=(section*2,f,n)
                        # Prefer the original camera if both reconstructions measured the very same physical choice.
                        rows=[r for r in rows if not(r[0]==seed and r[3]==key)]
                        rows.append((seed,encode(s,n,v["geometry"]),dt,key,"original section camera"))
        seeds={r[0] for r in rows}
        if seen&seeds:raise ValueError("Traffic crosses splits")
        seen|=seeds;groups[group]=rows
    return groups


def fit(rows,settings):
    # The soft paired-action SFT target has log-odds proportional to measured time benefit with bounded influence.
    return dict(points=np.stack([r[1] for r in rows]),seeds=np.asarray([r[0] for r in rows],dtype="i8"),
                logits=np.clip([r[2]/5. for r in rows],-4.,4.),
                scales=np.array([.55,.62,.39,.55,.82,2.0,.9]),settings=np.array(settings))


def stats(out):
    by=defaultdict(list);gains=[];positive=bad=beneficial=0
    for row,offset in out:
        seed,_,dt,_,_=row
        # This screening result describes conditional effects at three possible parent logit margins.
        # The original D1's real choice and confidence are measured separately in physical rollouts.
        vs=[-dt if offset < -margin else 0. for margin in (.25,.65,1.15)]
        by[seed].append(float(np.mean(vs)));gains+=vs
        if dt>=4:beneficial+=1;positive+=int(max(vs)==min(vs)==0)
        if offset<-.65 and dt<=-4:bad+=1
    return dict(rows=len(out),seeds=len(by),scoreS=float(sum(np.mean(g) for g in by.values())),worstHarmS=max([0.]+[-v for v in gains]),
                avoidedCost=bad,usefulPasses=beneficial,untouchedUsefulPasses=positive,subtractions=int(sum(off<0 for _,off in out)))


def evaluate(m,rows):return stats([(r,correction(r[1],m)) for r in rows])


def run(archive,bridge,parent,out):
    out.mkdir(parents=True,exist_ok=True);sets=cases(archive,bridge);tr=sets["train"];ids=sorted(set(r[0] for r in tr));trials=[]
    for w in (.43,.7,1.05):
        for t in (.35,.85):
            for a in (.8,1.4):
                cfg=(w,t,a);pred=[]
                for hold in ids:
                    m=fit([r for r in tr if r[0]!=hold],cfg)
                    pred.extend((r,correction(r[1],m)) for r in tr if r[0]==hold)
                g=stats(pred);trials.append((g["scoreS"]-2*g["worstHarmS"],cfg,g))
    score,cfg,cv=max(trials,key=lambda v:v[0]);m=fit(tr,cfg);res={k:evaluate(m,v) for k,v in sets.items()}
    report=dict(passed=False,settings=cfg,crossValidation=cv,splits=res,sourceHashes={k:sha(archive/(k+".jsonl")) for k in sets},
                trainSeeds=ids,excluded=sorted(HOLD),selection=trials)
    validation,test=res["validation"],res["test"]
    if (score>0 and cv["avoidedCost"]>0 and min(validation["scoreS"],test["scoreS"])>=0 and max(validation["worstHarmS"],test["worstHarmS"])<=4 and validation["avoidedCost"]+test["avoidedCost"]>0 and min(validation["usefulPasses"],test["usefulPasses"])>0 and all(v["untouchedUsefulPasses"]==v["usefulPasses"] for v in (validation,test))):
        ck=out/"checkpoint";ck.mkdir(exist_ok=True);shutil.copy2(parent/WEIGHTS,ck/WEIGHTS)
        save_file({k:np.ascontiguousarray(v) for k,v in m.items()},str(ck/FILE),metadata=dict(schema=SCHEMA,base=sha(ck/WEIGHTS)))
        mm=load(ck/FILE,ck/WEIGHTS)
        for rows in sets.values():
            for _,x,_,_,_ in rows:
                if correction(x,mm)!=correction(x,m):raise ValueError("Changed decision after reload")
        report.update(passed=True,reloadRows=sum(map(len,sets.values())))
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False));print({k:v for k,v in report.items() if k not in ("selection","sourceHashes")},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","bridge","parent","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
