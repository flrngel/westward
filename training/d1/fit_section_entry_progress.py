"""Post-train native pass choices with measurements from fresh traffic and actual D1 continuations."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from demonstrated_choices import extract
from drivers.local_vision.entry_progress import predict,SCHEMA
from drivers.local_vision.lane_decisions import FILE
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.maneuver_features import WEIGHTS
from fit_entry_progress import evidence,fit,grade
from fit_lane_decisions import assemble
from reuse_answer_slots import prepare,signature
from section_entry_examples import build
from teacher_queue_returns import sha


def run(original,sites,navs,parent,out):
    media=out/"photos";data=out/"data"
    for q in (media,data):q.mkdir(parents=True,exist_ok=True)
    existing=media/"prior"
    if not existing.exists():existing.symlink_to((original/"photos").resolve(),target_is_directory=True)
    if existing.resolve()!=(original/"photos").resolve():raise ValueError("Different source montage")
    stats={};groups={};overlap=set()
    for g in ("train","validation","test"):
        old=[json.loads(l) for l in (original/"data"/(g+".jsonl")).open()]
        for z in old:z["input"]["image"]="prior/"+z["input"]["image"]
        new=list(build(sites,navs,media,g));qs=old+new
        seen=set();seeds=set()
        for z in qs:
            i=z["input"];sig=signature(i);key=(i["seed"],i["section"],i["frame"])
            if sig in seen or key in seen or i["seed"]==61583:raise ValueError("Overlapping examples or scored traffic")
            seen.update((sig,key));seeds.add(i["seed"])
        if seeds & overlap:raise ValueError("Cross-split traffic")
        overlap|=seeds
        stats[g]=dict(previous=len(old),added=len(new),seeds=len(seeds))
        (data/(g+".jsonl")).write_text("".join(json.dumps(q,allow_nan=False)+"\n" for q in qs))
    prepare(media,data,[original/"data"])
    raw=extract(media,data);base=ManeuverAdapter(parent);sets={g:assemble(q,base) for g,q in raw.items()}
    train=sets["train"];native={}
    for row in train:
        sid,sec,fr=row[-1]
        if sec>=0:continue
        diff=evidence(row)
        if diff and (min(diff)>6 or max(diff)<-6):
            native[sid,fr]=next(iter(row[4])) if min(diff)>6 else "proceed"
    if len(set(n.startswith("change_") for n in native.values()))!=2:raise ValueError("Missing opposite native evidence")
    candidates=[];history=[]
    for reg in (.025,.10,.40):
        for share in (.25,.50):
            fitted=fit(train,reg,share);tr=grade(train,fitted)
            retained=all(native.get((s,f),k)==k for s,f,k in tr["student"])
            scores=[]
            for seed in sorted({r[-1][0] for r in train}):
                m=fit([r for r in train if r[-1][0]!=seed],reg,share)
                held=[r for r in train if r[-1][0]==seed];res=grade(held,m)
                scores.append((res["gain"]-.75*res["downsideM"])/len(set(r[-1][:2] for r in held)))
            score=float(np.mean(scores))
            history.append(dict(reg=reg,nativeShare=share,retained=retained,heldTrafficScore=score))
            if retained and score>0:candidates.append((score,reg,share,fitted,tr))
    result=dict(passed=False,population=stats,trainingSelection=history)
    if candidates:
        score,reg,share,m,tr=max(candidates,key=lambda c:c[:3])
        v=grade(sets["validation"],m)
        result.update(selected=dict(reg=reg,nativeShare=share,score=score),training=tr,validation=v)
        if v["win"] and v["gain"]>12 and not v["loss"] and not v["unsupported"]:
            test=grade(sets["test"],m);result["independent"]=test
            if test["win"] and test["gain"]>12 and not test["loss"] and not test["unsupported"]:
                ck=out/"checkpoint";ck.mkdir(exist_ok=True)
                for f in parent.glob("*.safetensors"):shutil.copy2(f,ck/f.name)
                save_file({k:np.ascontiguousarray(a,"f8") for k,a in m.items()},str(ck/FILE),metadata=dict(schema=SCHEMA,parent=sha(ck/WEIGHTS)))
                reader=ManeuverAdapter(ck)
                for g,rs in raw.items():
                    for (n,h,s,p,*_),t in zip(rs,sets[g],strict=True):
                        np.testing.assert_allclose(reader.predict(n,h,s,p),predict(n,h,s,t[3],m),rtol=0,atol=1e-9)
                result.update(passed=True,reloaded=sum(map(len,raw.values())))
    (out/"report.json").write_text(json.dumps(result,allow_nan=False,indent=2));print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("original","sites","navs","parent","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
