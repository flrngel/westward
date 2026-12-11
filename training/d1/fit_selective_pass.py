"""Fit a one-sided D1 intervention only for high-margin counterfactual decisions."""
import argparse, json
from pathlib import Path
import numpy as np

from fit_native_pass_slots import read, learn, grade, vector, outcome


def ranked(inputs, model):
    for row in inputs:
        direction = outcome(row, model)
        x, _, _, z = vector(row, model)
        b = model["beta"]
        margin = -float(z+np.clip(x[:len(b)]@b,-1.8,1.8))
        yield margin, direction


def evaluate(records, cutoff):
    return grade((k,c,t) if margin>=cutoff and c<0 else (k,0,0.)
                 for margin,(k,c,t) in records)


def run(src, parent, out):
    data = read(src, parent)
    rows = data["train"]
    seeds = sorted(set(q[-1] for q in rows))
    trials = []
    for width in (4,12,14):
        for decay in (.03,.12,.5):
            pairs = []
            for k in seeds:
                m = learn([r for r in rows if r[-1]!=k],decay,width)
                pairs.extend(ranked((r for r in rows if r[-1]==k), m))
            for cutoff in (.25,.5,.75,1.):
                trials.append(dict(width=width,decay=decay,cutoff=cutoff,cv=evaluate(pairs,cutoff)))
    ok = [a for a in trials if a["cv"]["seconds"]>0 and a["cv"]["seedsWithMaterialGains"]>=2
          and a["cv"]["largestLoss"]<=3.]
    result = dict(trials=trials,passed=False)
    if ok:
        best = max(ok,key=lambda a:(a["cv"]["seconds"],a["decay"],-a["width"],a["cutoff"]))
        m = learn(rows,best["decay"],best["width"])
        scores = {k:evaluate(ranked(v,m), best["cutoff"]) for k,v in data.items()}
        passed = (all(v["largestLoss"]<=3 and v["seconds"]>=0 for v in scores.values())
                  and scores["validation"]["seconds"]+scores["test"]["seconds"]>0)
        result.update(scores=scores,selected=best,passed=bool(passed))
        if passed:
            np.savez_compressed(out.with_suffix(".npz"),cutoff=np.array([best["cutoff"]]),**m)
    out.write_text(json.dumps(result,indent=2))
    print(result.get("selected"),result.get("scores"),result["passed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("src","parent","out"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
