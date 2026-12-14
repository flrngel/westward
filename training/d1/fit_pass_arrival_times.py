"""Train native D1 on how soon alternative choices actually pass downstream route milestones."""
import argparse,json,shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from collect_early_lane_sites import SETTINGS
from demonstrated_choices import extract
from drivers.local_vision.entry_progress import pair,predict,SCHEMA
from drivers.local_vision.lane_decisions import FILE
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from fit_entry_progress import fit
from fit_lane_decisions import assemble
from native_entry_examples import independent_pairs
from pass_arrival_values import from_logs,from_departure,seconds
from reuse_answer_slots import prepare
from teacher_queue_returns import sha


def clock(r):
    n,h,s,p,b,loc=r;ab=pair(n,s,p)
    if ab is not None and ab[1] in b and "clock" in b[ab[1]]:
        return seconds(b[ab[1]]["clock"])


def evaluate(rows,m):
    windows=defaultdict(list);unknown=0;changes=0;native={};seeds=set()
    for r in rows:
        n,h,s,p,arm,loc=r;prior=n[np.argmax(p)];now=n[np.argmax(predict(n,h,s,p,m))];dt=clock(r)
        if loc[1]<0 and dt is not None:
            native[f"{loc[0]}/{loc[2]}"]=dict(chosen=now,gainSecondsForPass=dt,
                consistent=(abs(dt)<1.5 or (now.startswith("change_")==(dt>0))))
        if now!=prior and dt is None:unknown+=1
        if dt is None:continue
        change=now!=prior;gain=dt*(1 if now in arm else -1) if change else 0.
        k=(loc[0],loc[1],loc[2]//600)
        windows[k].append(gain);changes+=int(change)
        if gain>1:seeds.add(loc[0])
    values=[float(np.mean(v)) for v in windows.values()]
    return dict(changes=changes,unknown=unknown,windows=len(values),improvedSeeds=len(seeds),
                gainS=sum(values),downsideS=-sum(min(0.,v) for v in values),worstS=min(values,default=0),native=native)


class MissingActivations(Exception):
    """The exact camera input needs a serialized native feature extraction."""


def run(previous,source,positive,negative,pairs,site_clocks,baseline,cache,out,left_pairs=None,scout=None,more_left_pairs=None,more_scout=None,require_cached=False,prior_clocks=None,native_navigation=None,temporal_evidence=False,nonregression_screen=False):
    if bool(left_pairs)!=bool(scout):raise ValueError("A verified scout and native pair directory are needed together")
    if bool(more_left_pairs)!=bool(more_scout):raise ValueError("Missing extended traffic source")
    data=out/"data";media=out/"photos";data.mkdir(parents=True,exist_ok=True);media.mkdir(exist_ok=True)
    prior=media/"prior"
    if not prior.exists():prior.symlink_to((previous/"photos").resolve(),target_is_directory=True)
    if prior.resolve()!=(previous/"photos").resolve():raise ValueError("Different source images")
    pop={};split_seeds=set()
    for group in ("train","validation","test"):
        used=set();traffic=set();rows=[];by={}
        for seed in SETTINGS[group]:
            for sec in range(len(SETTINGS["stations"])):
                d=site_clocks/str(seed)/str(sec);c=json.loads((d/"receipt.json").read_text());f=d/"clocks.jsonl"
                if c["seed"]!=seed or c["section"]!=sec or c["clocks"]!=sha(f):raise ValueError("Unverified measured clock")
                for l in f.open():
                    v=json.loads(l);by[seed,sec,v["frame"]]=v["arms"]
        previous_cases=previous/"data"/(group+".jsonl");prior={}
        if prior_clocks:
            f=prior_clocks/(group+".jsonl");card=json.loads((prior_clocks/(group+".json")).read_text())
            if card["source"]!=sha(previous_cases) or card["clocks"]!=sha(f):raise ValueError("Different prior clock population")
            for l in f.open():
                v=json.loads(l);key=(v["seed"],v["section"],v["frame"])
                if key in by or key in prior:raise ValueError("Overlapping prior clocks")
                prior[key]=(v["arms"],v["pixels"])
            if card["cases"]!=len(prior):raise ValueError("Incomplete remeasured clocks")
        for l in previous_cases.open():
            z=json.loads(l);i=z["input"];key=(i["seed"],i["section"],i["frame"]);i["image"]="prior/"+i["image"]
            if key in by:
                for k,b in z["target"]["arms"].items():b["clock"]=by[key][k]
            elif key in prior:
                arms,pixels=prior.pop(key)
                if set(arms)!=set(z["target"]["arms"]) or pixels!=i["pixels"]:raise ValueError("Different paired camera inputs")
                for k,b in z["target"]["arms"].items():b["clock"]=arms[k]
            elif i["section"]<0 and group=="train":
                side=next(iter(z["target"]["arms"]));folder=positive if side=="change_left" else negative
                if native_navigation:
                    from native_entry_examples import measured
                    if json.loads(source.with_suffix(".result.json").read_text())["decisionInputSchema"]!="road-lane-horizon":
                        raise ValueError("Same-policy labels require prospective lane context throughout")
                    z,meta=measured(source,folder,native_navigation/f"{i['seed']}-itinerary.json",baseline,media/"native")
                    i=z["input"]
                    if (i["seed"],i["section"],i["frame"])!=key or meta["passChoice"]!=side:raise ValueError("Different original native fork")
                z["target"]["arms"][side]["clock"]=from_departure(source,folder,z)
            elif prior_clocks:raise ValueError("No measured crossing time for "+str(key))
            else:continue
            rows.append(z);used.add(key);traffic.add(key[0])
        if prior:raise ValueError("Unexpected unused clock")
        if group=="train":
            for folder,placement in [(pairs,None)]+([(left_pairs,scout)] if scout else [])+([(more_left_pairs,more_scout)] if more_scout else []):
                count=0
                for z,meta in independent_pairs(folder,baseline,media,scout=placement):
                    i=z["input"];k=(i["seed"],i["section"],i["frame"]);side=meta["passChoice"]
                    if k in used:raise ValueError("Duplicate native clock")
                    z["target"]["arms"][side]["clock"]=from_logs(folder/str(i["seed"]),z)
                    rows.append(z);used.add(k);traffic.add(i["seed"]);count+=1
                if placement and not count:raise ValueError("No verified new native left pass")
        if 61583 in traffic or traffic & split_seeds:raise ValueError("Split leak")
        split_seeds |= traffic;pop[group]=dict(rows=len(rows),trafficSeeds=len(traffic))
        (data/(group+".jsonl")).write_text("".join(json.dumps(z,allow_nan=False)+"\n" for z in rows))
    reuse=prepare(media,data,[previous/"data",*cache])
    if require_cached and any(v["matched"]!=v["rows"] for v in reuse.values()):
        raise MissingActivations(str(reuse))
    raw=extract(media,data);head=ManeuverAdapter(baseline)
    sets={g:assemble(rr,head) for g,rr in raw.items()};train=[r for r in sets["train"] if clock(r) is not None]
    opts=[];history=[];seeds=sorted({r[-1][0] for r in train});rep=dict(passed=False,population=pop,verifiedFrozenInputs=reuse,screen=("nonregression before physical transfer" if nonregression_screen else "positive measured clock gain"))
    for reg in (.03,.12,.48):
        for share in (.25,.5):
            score=0.
            for seed in seeds:
                m=fit([r for r in train if r[-1][0]!=seed],reg,share,clock,temporal_evidence)
                val=evaluate([r for r in train if r[-1][0]==seed],m)
                score+=(val["gainS"]-.5*val["downsideS"])/max(1,val["windows"])/len(seeds)
            fitted=fit(train,reg,share,clock,temporal_evidence);tr=evaluate(train,fitted)
            ok=all(v["consistent"] for v in tr["native"].values())
            history.append(dict(reg=reg,nativeShare=share,crossSeedSeconds=score,nativeConsistent=ok))
            if score>0 and ok:opts.append((score,reg,share,fitted,tr))
    rep["trainingSelection"]=history
    if opts:
        score,reg,share,m,tr=max(opts,key=lambda v:v[:3]);rep.update(training=tr,selected=[reg,share])
        def useful(g):
            z=evaluate(sets[g],m);rep[g]=z
            if nonregression_screen:
                return tr["improvedSeeds"]>=2 and tr["gainS"]>=10 and z["worstS"]>=-1 and z["gainS"]>=0 and not z["unknown"]
            return z["improvedSeeds"]>=1 and z["gainS"]>=2 and z["worstS"]>=-3 and not z["unknown"]
        if useful("validation") and useful("test"):
            ck=out/"checkpoint";ck.mkdir(exist_ok=True)
            for f in baseline.glob("*.safetensors"):shutil.copy2(f,ck/f.name)
            save_file({k:np.ascontiguousarray(a,"f8") for k,a in m.items()},str(ck/FILE),metadata=dict(schema=SCHEMA,parent=sha(ck/WEIGHTS)))
            loaded=ManeuverAdapter(ck)
            for g,rs in raw.items():
                for (n,h,s,p,*_),t in zip(rs,sets[g],strict=True):
                    np.testing.assert_allclose(loaded.predict(n,h,s,p),predict(n,h,s,t[3],m),rtol=0,atol=1e-9)
            rep.update(passed=True,reloaded=sum(map(len,raw.values())))
    (out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False));print(rep,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("previous","source","positive","negative","pairs","site_clocks","baseline","out"):p.add_argument(k,type=Path)
    p.add_argument("--more-scout",type=Path);p.add_argument("--more-left-pairs",type=Path)
    p.add_argument("--scout",type=Path);p.add_argument("--left-pairs",type=Path)
    p.add_argument("--nonregression-screen",action="store_true",help="Screen for regression before an independent closed-loop comparison.")
    p.add_argument("--temporal-evidence",action="store_true")
    p.add_argument("--native-navigation",type=Path,help="Replace earlier off-policy labels with freshly matched native continuations.")
    p.add_argument("--prior-clocks",type=Path)
    p.add_argument("--require-cached",action="store_true",help="Refuse to load D1 when a measured input is missing from the cache.")
    p.add_argument("--cache",type=Path,required=True,nargs="+")
    try:run(**vars(p.parse_args()))
    except MissingActivations as err:
        print(err,flush=True);raise SystemExit(75)
