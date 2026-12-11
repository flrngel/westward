"""Fit and test native D1 lane decisions with equal weight per physical opening and trip."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from demonstration_seeds import splits
from demonstrated_choices import extract
from drivers.local_vision.lane_decisions import FILE
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.route_lane_policy import SCHEMA, options, predict
from fit_lane_decisions import assemble
from fit_route_lane_policy import learn
from teacher_queue_returns import sha


def prepare(cases, out):
    d = out / "data"
    d.mkdir(exist_ok=True, parents=True)
    stats = {}
    for group, seeds in splits(True).items():
        rows, seen, pos, neg, clusters = [], set(), set(), set(), set()
        for seed in seeds:
            for mode in ("entry", "return"):
                root = cases / mode / str(seed)
                path = root / "cases.jsonl"
                rec = json.loads((root / "receipt.json").read_text())
                if (not rec["temporal"] or rec["seed"] != seed or rec["partial"] or
                        rec["returning"] != (mode == "return") or rec["cases"] != sha(path)):
                    raise ValueError("Wrong physical branch source")
                for line in path.open():
                    z = json.loads(line)
                    i, arms = z["input"], z["target"]["arms"]
                    key = (seed, i["frame"])
                    if key in seen or i["seed"] != seed or not i["state"]["temporal"]["trigger"]:
                        raise ValueError("Duplicate or unscheduled native decision")
                    thru, modes = options(i["menu"], i["state"])
                    if not thru or not arms or any(modes.get(n) != mode for n in arms):
                        raise ValueError("Unmeasured menu")
                    seen.add(key)
                    cluster = (seed, i["section"])
                    clusters.add(cluster)
                    for b in arms.values():
                        delta = b["delta"]
                        if delta is not None and delta > 6:
                            pos.add(cluster)
                        if delta is not None and delta < -6:
                            neg.add(cluster)
                    rows.append(z)
        stats[group] = dict(rows=len(rows), clusters=len(clusters), positive=len(pos), negative=len(neg))
        (d / f"{group}.jsonl").write_text("".join(json.dumps(z)+"\n" for z in rows))
    return d, stats


def score(rows, weights):
    windows, changed, invalid = defaultdict(list), 0, 0
    for names, hidden, state, prior, arms, loc in rows:
        old = names[np.argmax(prior)]
        new = names[np.argmax(predict(names, hidden, state, prior, weights))]
        key = tuple(loc[:2])
        if old == new:
            windows[key].append(0.)
            continue
        changed += 1
        thru, options_ = options(names, state)
        n = old if old in options_ else new
        measured = arms.get(n)
        if not measured or (old not in thru and new not in thru):
            invalid += 1
            continue
        d = measured["delta"]
        if d is None or not measured["shift" if n==new else "keep"]["valid"]:
            invalid += 1
            continue
        windows[key].append(d if n == new else -d)
    v = [float(np.mean(a)) for a in windows.values()]
    return dict(queries=len(rows), changed=changed, invalid=invalid, signedGainM=sum(v),
                winningWindows=sum(a > 6 for a in v), losingWindows=sum(a < -6 for a in v))


def good(r):
    return r["winningWindows"]>=2 and r["winningWindows"]>r["losingWindows"] and r["signedGainM"]>0 and not r["invalid"]


def run(cases, photos, parent, out):
    data, stats=prepare(cases,out)
    r=dict(passed=False, population=stats)
    def end():
        (out/"report.json").write_text(json.dumps(r,indent=2,allow_nan=False))
        print({k:v for k,v in r.items() if k!="development"},flush=True)
    if min(stats["train"][k] for k in ("positive","negative"))<2 or min(v["clusters"] for v in stats.values())<2:
        r["reason"]="Too few independent signed training or evaluation windows";end();return
    native=extract(photos,data); parent_head=ManeuverAdapter(parent)
    rows={k:assemble(v,parent_head) for k,v in native.items()};best=None;log=[]
    for reg,m in learn(rows["train"],balance_windows=True):
        for cut in (.53,.61,.7,.8):
            for risk in (.2,.4,.6):
                m["policyLimits"]=np.array([cut,risk,cut-.08]);q=score(rows["validation"],m)
                log.append(dict(reg=reg,cut=cut,risk=risk,**q));rank=(q["signedGainM"],q["winningWindows"],cut,-risk)
                if good(q) and (best is None or rank>best[0]):best=rank,{k:v.copy() for k,v in m.items()},q
    r["development"]=log
    if not best:r["reason"]="No independent validation advantage";end();return
    _,m,val=best; ck=out/"checkpoint";ck.mkdir(exist_ok=True)
    for f in parent.glob("*.safetensors"):shutil.copy2(f,ck/f.name)
    save_file({k:np.ascontiguousarray(v,"f8") for k,v in m.items()},str(ck/FILE),metadata={"parent":sha(ck/WEIGHTS),"schema":SCHEMA})
    loaded=ManeuverAdapter(ck)
    for k,items in native.items():
        for (n,h,s,p,*_),row in zip(items,rows[k],strict=True):
            np.testing.assert_allclose(loaded.predict(n,h,s,p),predict(n,h,s,row[3],m),rtol=0,atol=1e-9)
    test=score(rows["test"],m)
    r.update(passed=good(test),selectedValidation=val,independent=test,verifiedAfterReload=sum(map(len,native.values())));end()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cases","photos","parent","out"):p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
