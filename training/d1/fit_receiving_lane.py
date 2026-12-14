"""A rear-response separator trained on verified photographic returns, split by traffic."""
import argparse,hashlib,json,shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from drivers.local_vision.receiver_evidence import FILE,SCHEMA,load,reserve
from drivers.local_vision.maneuver_features import WEIGHTS

GROUPS={"train":(361003,361019,361037,361051),"validation":(363017,363029),"test":(367043,367021)}


def examples(root):
    for epoch in (409,412):
        for group,seeds in GROUPS.items():
            for original in seeds:
                for site in ("bridge","ramp"):
                    seed=original
                    case=root/f"round{epoch}/cases/{seed}-{site}.json"
                    q=json.loads(case.read_text())
                    if not q["at"]:
                        continue
                    img=root/f"round413/cameras-{epoch}"/case.name
                    # The original approach fails before the exposure in Chrome.
                    # Replace only this held-out slot, using the first reachable
                    # repeat in the predeclared browser_validation_return order.
                    if (epoch,group,seed,site)==(412,"validation",363017,"bridge") and not img.exists():
                        alt=root/"round429/cases"
                        for candidate in (353017,353039):
                            if not (alt/f"{seed}-bridge.failed").is_file():
                                raise ValueError("Missing proof of unavailable validation approach")
                            seed=candidate
                            case=alt/f"{seed}-bridge.json"
                            if case.is_file():
                                break
                        q=json.loads(case.read_text())
                        img=root/"round429/cameras"/case.name
                    photo=json.loads(img.read_text())
                    if (q["seed"]!=seed or q["site"]!=site or q["sha"]!=photo["source"] or photo["seed"]!=seed or photo["site"]!=site
                            or photo["frame"]!=q["at"]["frame"] or len(photo["camera"])!=64
                            or hashlib.sha256(case.with_suffix(".tape.gz").read_bytes()).hexdigest()!=q["sha"]):
                        raise ValueError("Different camera source")
                    result=(q["outcomes"] if photo.get("originalTrafficMatched",True) else
                            json.loads(img.with_suffix(".browser-proof").read_text())["outcomes"])
                    run=result["results"]["3.4"]
                    if (not result["repeated"] or run["unsafeRear"]!=photo["physical"]["3.4"]["unsafeRear"]
                            or result["frame"]!=photo["frame"] or result["seed"]!=seed):
                        raise ValueError("Unverified return")
                    yield dict(seed=seed,site=site,frame=photo["frame"],group=group,clear=not run["unsafeRear"],
                               safe=run["ok"],reserve=reserve(photo["observations"]))


def separator(rows):
    neg=[0.]+[r["reserve"] for r in rows if r["reserve"] is not None and not r["clear"]]
    pos=[r["reserve"] for r in rows if r["reserve"] is not None and r["clear"] and r["reserve"]>max(neg)]
    if pos:
        return .5*(max(neg)+min(pos))


def grade(rows,cut):
    yes=[r for r in rows if cut is not None and r["reserve"] is not None and r["reserve"]>=cut]
    return dict(n=len(rows),affirmative=len(yes),unsafeRear=sum(not r["clear"] for r in yes),
                unsafe120s=sum(not r["safe"] for r in yes),seeds=sorted(set(r["seed"] for r in yes)))


def run(root,parent,out):
    rows=list(examples(root))
    if len(rows)!=23:
        raise ValueError("Incomplete paired traffic")
    train=[r for r in rows if r["group"]=="train"]
    cut=separator(train)
    folds={}
    for seed in GROUPS["train"]:
        threshold=separator([r for r in train if r["seed"]!=seed])
        folds[seed]=grade([r for r in train if r["seed"]==seed],threshold)
    groups={k:grade([r for r in rows if r["group"]==k],cut)for k in GROUPS}
    good=(all(r["affirmative"] and not r["unsafeRear"] and not r["unsafe120s"] for r in groups.values())
          and len(groups["train"]["seeds"])>=2
          and sum(r["affirmative"]for r in folds.values())>=2 and not any(r["unsafeRear"]for r in folds.values()))
    report=dict(rows=rows,passed=good,groups=groups,folds=folds,minimum=cut)
    if good:
        ck=out/"checkpoint";ck.mkdir(parents=True,exist_ok=True)
        shutil.copy2(parent/WEIGHTS,ck/WEIGHTS)
        save_file(dict(minimum=np.array([cut])),str(ck/FILE),metadata=dict(schema=SCHEMA,base=hashlib.sha256((ck/WEIGHTS).read_bytes()).hexdigest()))
        if load(ck/FILE,ck/WEIGHTS)!=cut:
            raise ValueError("Different margin after reload")
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(groups,good)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","parent","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
