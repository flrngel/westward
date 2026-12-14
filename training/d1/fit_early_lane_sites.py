"""Train a D1 lane-return head from independent 120-second open-loop branch measurements."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from collect_early_lane_sites import SETTINGS
from demonstrated_choices import extract
from demonstration_seeds import splits
from drivers.local_vision.lane_decisions import FILE,SCHEMA,predict
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from fit_checked_lanes import grade,good
from fit_lane_decisions import assemble,fit
from teacher_queue_returns import sha


def make_data(sites,older,oldphotos,out):
    data=out/"data";media=out/"media"
    for d in (data,media):d.mkdir(parents=True,exist_ok=True)
    for n,p in (("new",sites),("old",oldphotos)):
        q=media/n
        if not q.exists():q.symlink_to(p.resolve(),target_is_directory=True)
        if q.resolve()!=p.resolve():raise ValueError("Changed source root")
    stats={};seen=set()
    for group in ("train","validation","test"):
        rows=[]
        def take(f,c,prefix,seed,section=None):
            if c["seed"]!=seed or sha(f)!=c["cases"]:raise ValueError("Changed measured cases")
            for l in f.open():
                q=json.loads(l);i=q["input"];im=Path(i["image"])
                if i["seed"]!=seed or (section is not None and i["section"]!=section) or im.is_absolute() or ".." in im.parts:
                    raise ValueError("Unexpected source location")
                key=(seed,i["section"],i["frame"]//600)
                if key in seen:raise ValueError("Duplicate measured decision")
                seen.add(key);i["image"]=str(Path(prefix)/im);rows.append(q)
        for s in SETTINGS[group]:
            for sec,station in enumerate(SETTINGS["stations"]):
                d=sites/str(s)/str(sec);c=json.loads((d/"receipt.json").read_text())
                if c["section"]!=sec or c["originStation"]!=station or c["tape"]!=sha(d/"wheel-drive.jsonl.gz"):
                    raise ValueError("Changed drive source")
                take(d/"cases.jsonl",c,"new",s,sec)
        if group=="train":
            for s in splits(True)["train"]:
                d=older/str(s);c=json.loads((d/"receipt.json").read_text())
                if c["partial"]:raise ValueError("Incomplete old instructor drive")
                take(d/"cases.jsonl",c,"old",s)
        arms=[b for q in rows for b in q["target"]["arms"].values()]
        stats[group]=dict(cases=len(rows),useful=sum(b["delta"] is not None and b["delta"]>6 for b in arms),
            harmful=sum(b["delta"] is not None and b["delta"]< -6 for b in arms),unverified=sum(b["delta"] is None for b in arms))
        (data/f"{group}.jsonl").write_text("".join(json.dumps(q,allow_nan=False)+"\n" for q in rows))
    return stats,data,media


def measure(rows,model):
    q=grade(rows,model);w=set();windows=set()
    for n,h,s,p,branches,loc in rows:
        j=n[int(np.argmax(predict(n,h,s,p,model)))];b=branches.get(j)
        if b and b["delta"] is not None and b["delta"]>6:
            w.add(loc[0]);windows.add((loc[0],loc[1],loc[2]//600))
    return dict(q,winningSeeds=len(w),winningWindows=len(windows))


def criterion(m):
    return good(m) and m["winningSeeds"]>=2 and m["advantageVsParent"]>0 and not m["unknownChanges"]


def run(sites,older,oldphotos,parent,out):
    counts,data,media=make_data(sites,older,oldphotos,out)
    rep=dict(passed=False,counts=counts)
    def write():
        (out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False))
        print(json.dumps({k:v for k,v in rep.items() if k!="validation"}),flush=True)
    if min(a["cases"] for a in counts.values())<3 or min(counts["train"][k] for k in ("useful","harmful"))<2:
        rep["reason"]="Insufficient independently measured useful or harmful choices";write();return
    raw=extract(media,data);base=ManeuverAdapter(parent);rows={k:assemble(t,base) for k,t in raw.items()};model=fit(rows["train"])
    best=None;validation=[]
    for risk in (.12,.3,.5,.7):
        for gain in (1.,8.,18.,38.,60.):
            model["criteria"]=np.array([risk,gain,6.])
            q=measure(rows["validation"],model);validation.append(dict(risk=risk,gain=gain,**q))
            rank=(q["advantageVsParent"],q["winningSeeds"],q["advantageVsStay"],-risk)
            if criterion(q) and (best is None or rank>best[0]):best=rank,model["criteria"].copy()
    rep["validation"]=validation
    if best:
        model["criteria"]=best[1];ck=out/"checkpoint";ck.mkdir(exist_ok=True)
        for f in parent.glob("*.safetensors"):shutil.copy2(f,ck/f.name)
        save_file({k:np.ascontiguousarray(t,"f8") for k,t in model.items()},str(ck/FILE),metadata={"schema":SCHEMA,"parent":sha(ck/WEIGHTS)})
        restored=ManeuverAdapter(ck)
        for group,lst in raw.items():
            for r,row in zip(lst,rows[group],strict=True):
                n,h,s,p,*_=r
                np.testing.assert_allclose(restored.predict(n,h,s,p),predict(n,h,s,row[3],model),rtol=0,atol=1e-9)
        q=measure(rows["test"],model);rep.update(independent=q,passed=criterion(q),verifiedAfterReload=sum(map(len,raw.values())),selected=best[1].tolist())
    else:rep["reason"]="No head improved independent validation travel with checked choices across two seeds"
    write()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("sites","older","oldphotos","parent","out"):p.add_argument(n,type=Path)
    run(**vars(p.parse_args()))
