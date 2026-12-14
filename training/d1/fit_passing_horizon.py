"""Post-train D1's pass-or-stay decision on what happens after the candidate lane ends."""
import argparse,copy,gzip,json,shutil
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from collect_opportunity_windows import SHORT
from demonstrated_choices import extract
from demonstration_seeds import splits
from drivers.local_vision.lane_decisions import FILE
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.passing_horizon import describe
from drivers.local_vision.route_lane_policy import SCHEMA,predict
from drivers.local_vision.sensor_harness import RouteEstimate
from fit_lane_decisions import assemble
from fit_route_lane_policy import learn
from fit_temporal_lane_returns import score
from teacher_queue_returns import sha


def prepare(root,timed,cams,navs,witness,out):
    d=out/"data";d.mkdir(parents=True,exist_ok=True);media=out/"photos";media.mkdir(exist_ok=True)
    for name,src in (("short",root),("historical",cams),("student",witness)):
        sym=media/name
        if not sym.exists():sym.symlink_to(src.resolve(),target_is_directory=True)
        if sym.resolve()!=src.resolve():raise ValueError("Different source media")
    stats={}
    for group in ("train","validation","test"):
        rows=[];seen=set();sign={s:set() for s in ("up","down")}
        def add(z,prefix):
            i=z["input"];key=(i["seed"],i["section"],i["frame"])
            if key in seen or Path(i["image"]).is_absolute() or ".." in Path(i["image"]).parts:raise ValueError("Duplicate or invalid camera source")
            # A demonstration controller crossing red a minute downstream is not
            # a local label for rejecting the original lane. Archive that fork but
            # only train physical preferences when both complete arms were clean.
            if not all(b["keep"]["valid"] and b["shift"]["valid"] for b in z["target"]["arms"].values()):return
            seen.add(key);i["image"]=str(Path(prefix)/i["image"]);target={}
            for k,b in z["target"]["arms"].items():
                if "passingLane" not in i["state"]["feasiblePaths"][k]:raise ValueError("Missing prospective navigation")
                stay=b["keep"];go=b["shift"]
                # The late outcome is primary. A three-second or first-minute gain
                # does not pay for a later dead end. Preserve both measurements.
                delta=None
                if stay["valid"] and go["valid"]:
                    delta=go["end"]-stay["end"]
                    if go.get("arrived") and stay.get("arrived"):delta+=6.*(stay["elapsedS"]-go["elapsedS"])
                target[k]={**b,"delta":delta,"earlierSignedM":go["mid"]-stay["mid"] if delta is not None else None}
                if delta is not None and abs(delta)>6:sign["up" if delta>0 else "down"].add(key[:2])
            rows.append(dict(input=i,target=dict(arms=target)))
        for s in SHORT[group]:
            for idx in range(len(SHORT["sites"])):
                p=root/str(s)/str(idx*2);c=json.loads((p/"receipt.json").read_text())
                if c["seed"]!=s or c["mode"]!="entry" or c["section"]!=idx*2 or c["cases"]!=sha(p/"cases.jsonl") or c["source"]!=sha(p/"source-controls.json"):raise ValueError("Unverified new traffic")
                for l in (p/"cases.jsonl").open():add(json.loads(l),"short")
        if group=="train":
            for s in splits(True)["train"]:
                rt=RouteEstimate(json.loads((navs/f"{s}-itinerary.json").read_text()));g=timed/"entry"/str(s);f=g/"cases.jsonl"
                if json.loads((g/"receipt.json").read_text())["cases"]!=sha(f):raise ValueError("Unverified historical returns")
                rs={a["input"]["frame"]:a for l in f.open() if (a:=json.loads(l))}
                for l in gzip.open(cams/str(s)/"camera-choices.jsonl.gz","rt"):
                    a=json.loads(l);fr=a["frame"]
                    if fr not in rs:continue
                    z=rs.pop(fr);i=z["input"];rt.station=a["observation"]["routeEstimate"]["stationM"]
                    if a["pixels"]!=i["pixels"] or a["state"]!=i["state"] or a["query"]!=i["query"]:raise ValueError("Different historical model request")
                    describe(i["state"],i["query"],{p["name"]:p for p in a["scene"]["plans"] if p["allowed"]},rt)
                    add(z,"historical")
                if rs:raise ValueError("Missing original observations")
            if (witness/"case.json").is_file():
                z=json.loads((witness/"case.json").read_text());w=json.loads((witness/"comparison.json").read_text())
                if not w["physical"]["repeated"] or z["input"]["pixels"]!=w["pixelSHA256"] or z["input"]["seed"] not in splits(True)["train"]:raise ValueError("Unverified student fork")
                # A student trajectory is a separate episode from its teacher.
                z["input"]["section"]=-z["input"]["section"]-1;add(z,"student")
        stats[group]=dict(cases=len(rows),positiveWindows=len(sign["up"]),negativeWindows=len(sign["down"]))
        (d/f"{group}.jsonl").write_text("".join(json.dumps(a,allow_nan=False)+"\n" for a in rows))
    return d,media,stats


def grade(rows,m):
    q=score(rows,m);improved=set()
    for a in rows:
        n,h,s,p,branches,loc=a;old=n[np.argmax(p)];new=n[np.argmax(predict(n,h,s,p,m))]
        if new==old:continue
        b=branches.get(new,branches.get(old))
        if not b or b["delta"] is None:continue
        if b["delta"]*(1 if new in branches else -1)>6:improved.add(loc[0])
    q["winningSeeds"]=len(improved)
    return q


def good(q):
    return q["winningSeeds"]>=2 and q["winningWindows"]>=2 and q["signedGainM"]>12 and q["winningWindows"]>q["losingWindows"] and not q["invalid"]


def run(root,timed,cams,navs,witness,parent,out):
    d,media,stats=prepare(root,timed,cams,navs,witness,out);rep=dict(population=stats,passed=False)
    def write():
        (out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False))
        print({k:v for k,v in rep.items() if k!="validation"},flush=True)
    if min(stats["train"][k] for k in ("positiveWindows","negativeWindows"))<2 or min(v["cases"] for v in stats.values())<3:
        rep["reason"]="Insufficient independent signed driving outcomes";write();return
    raw=extract(media,d);base=ManeuverAdapter(parent);rows={k:assemble(v,base) for k,v in raw.items()};best=None;log=[]
    for reg,m in learn(rows["train"],balance_windows=True,horizon_input=True):
        for cut in (.53,.61,.7,.8):
            for risk in (.2,.4,.6):
                m["policyLimits"]=np.array([cut,risk,cut-.08]);q=grade(rows["validation"],m);rank=q["signedGainM"],q["winningWindows"],cut,-risk
                log.append(dict(reg=reg,risk=risk,cut=cut,**q))
                if good(q) and (best is None or rank>best[0]):best=rank,{k:v.copy() for k,v in m.items()},q
    rep["validation"]=log
    if not best:rep["reason"]="No measured advantage on both validation trips";write();return
    _,m,q=best;ck=out/"checkpoint";ck.mkdir(exist_ok=True)
    for f in parent.glob("*.safetensors"):shutil.copy2(f,ck/f.name)
    save_file({k:np.ascontiguousarray(v,"f8") for k,v in m.items()},str(ck/FILE),metadata={"schema":SCHEMA,"parent":sha(ck/WEIGHTS)})
    (ck/"passing-horizon.json").write_text(json.dumps(dict(schema="westward-passing-horizon-v1",model=sha(ck/FILE))))
    loaded=ManeuverAdapter(ck)
    for k,vv in raw.items():
        for (n,h,s,p,*_),row in zip(vv,rows[k],strict=True):np.testing.assert_allclose(loaded.predict(n,h,s,p),predict(n,h,s,row[3],m),atol=1e-9,rtol=0)
    test=grade(rows["test"],m);rep.update(passed=good(test),independent=test,selectedValidation=q,verifiedAfterReload=sum(map(len,raw.values())));write()
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","timed","cams","navs","witness","parent","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
