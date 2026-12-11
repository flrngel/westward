"""Restore original D1 pass menus and image hashes for paired physical decision clocks."""
import argparse,copy,hashlib,json
from collections import Counter
from pathlib import Path
from PIL import Image

from fit_passing_cost import cases,HOLD
from incumbent_pass_cases import GROUPS
from drivers.local_vision.passing_cost import features, THROUGH

TAIL=" Consider the usable length of the passing lane and the need to merge back before it ends."


def normalize(data,n):
    row=copy.deepcopy(data)
    state=row["state"]
    q=row["query"]["maneuver"]
    menu=state["feasiblePaths"]
    if state["road"].get("merging") or len([k for k in menu if k.startswith("change_")])!=1:
        return
    plan=menu[n]
    if not plan.get("overtake") or not any(k in menu for k in THROUGH):
        return
    if "passingLane" in plan:
        plan.pop("passingLane")
        plan.pop("observedTraffic",None)
        if not q["instructions"].endswith(TAIL):
            raise ValueError("Unexpected optional-pass description")
        q["instructions"]=q["instructions"][:-len(TAIL)]
        side=n.split("_")[1];plan["overtake"]["continuingLane"]=side
        q["criteria"][n]=f"Enter the clearer continuing lane on the {side} before catching the slower queue."
    if tuple(menu)!=tuple(q["criteria"]) or "passingLane" in plan or "observedTraffic" in plan:
        raise ValueError("Inconsistent production menu")
    return row


def build(root,out):
    src=root/"round367/fit/data";bridge=root/"round371/cases";sections=root/"round381/cases"
    sets=cases(src,bridge,route_sections=sections)
    out.mkdir(parents=True,exist_ok=True)
    by={}
    for split,ids in GROUPS.items():
        for row in map(json.loads,(src/(split+".jsonl")).open()):
            i=row["input"]
            if i["seed"] in HOLD or i["section"]<0:
                continue
            for n in row["target"]["arms"]:
                if n in i["state"]["feasiblePaths"] and "passingLane" in i["state"]["feasiblePaths"][n]:
                    by[split,i["seed"],(i["section"],i["frame"],n)]=(i,src.parent/"photos",i["state"]["feasiblePaths"][n]["passingLane"])
        for seed in ids:
            for row in map(json.loads,(bridge/str(seed)/"cases.jsonl").open()):
                n=row["side"];i=row["input"]
                by[split,seed,(-1,row["frame"],n)]=(i,bridge,i["state"]["feasiblePaths"][n]["passingLane"])
    from collect_original_lanes import GROUPS as sections_by_seed
    for split,ids in sections_by_seed.items():
        for seed in ids:
            for f in (sections/str(seed)).glob("*/cases.jsonl"):
                for row in map(json.loads,f.open()):
                    if row["valid"]:
                        by[split,seed,(row["section"],row["frame"],row["side"])]=(row["input"],sections,row["geometry"])
    for split,rows in sets.items():
        counts=Counter()
        with (out/(split+".jsonl")).open("w")as fp:
            for seed,x,dt,key,source in rows:
                i,folder,geo=by[split,seed,key]
                section,frame,n=key
                prod=normalize(i,n)
                if not prod or prod["state"]["road"]["signalForOurApproach"] in ("red","amber"):
                    counts["unavailable"]+=1
                    continue
                pic=folder/i["image"]
                if not (x==features(prod["state"],n,geo)).all() or seed in HOLD:
                    raise ValueError("Unmatched geometry")
                with Image.open(pic)as img:
                    if hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()!=i["pixels"]:
                        raise ValueError("Archived pixel mismatch")
                prod.update(frame=frame,image=str(pic.relative_to(root)),seed=seed,section=section)
                fp.write(json.dumps(dict(input=prod,geometry=geo,name=n,seconds=dt,source=source),allow_nan=False)+"\n")
                counts[source]+=1
        print(split,dict(counts),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    build(**vars(p.parse_args()))
