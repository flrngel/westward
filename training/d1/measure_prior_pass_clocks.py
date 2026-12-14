"""Reproduce missing milestone times for the earlier measured D1 opportunity dataset."""
import argparse,hashlib,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from camera_tape_replay import REPLAY
from collect_opportunity_windows import SHORT,SKIP
from collect_recorded_maneuvers import equal_bus
from demonstration_seeds import splits
from pass_arrival_values import seconds
from teacher_queue_returns import sha


def measure(pg,frame,raw):
    clocks={}
    for side,v in raw.items():
        q=pg.evaluate("j=>rec.measureGapPreparation(j)",dict(seed=v["seed"],frame=frame,station=v["start"],side=v["side"],study="checkedLane",arrivalTimes=True))
        c={}
        for a in ("stay","shift"):
            new=q["arms"][a];c[a]=dict(markers=new.pop("markers"),firstAt=new.pop("firstAt"))
            if "elapsedS" not in v["arms"][a]:
                if new.pop("elapsedS")!=120 or new.pop("arrived"):raise ValueError("Changed terminal clock")
        if q!=v or not q["repeated"] or q["frame"]!=frame:raise ValueError("Different physical outcome or repeat at "+str(frame))
        seconds(c);clocks[side]=c
    return clocks


def run(previous,tapes,historical,short,out,url):
    out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page(viewport={"width":1600,"height":900});pg.route("**/prior-clocks",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"));pg.goto(url.rstrip("/")+"/prior-clocks")
            pg.evaluate("""async()=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed:8421});}""")
            for group in ("train","validation","test"):
                source=previous/"data"/(group+".jsonl");file=out/(group+".jsonl");receipt=out/(group+".json")
                if receipt.exists():
                    stored=json.loads(receipt.read_text())
                    if stored["source"]!=sha(source) or stored["clocks"]!=sha(file):raise ValueError("Different recovered clock registry")
                    continue
                jobs={}
                for l in source.open():
                    q=json.loads(l);i=q["input"];seed=i["seed"];sec=i["section"];fr=i["frame"];kind=i["image"].split("/")
                    if kind[:2] not in (["prior","historical"],["prior","short"]):continue
                    mode=kind[1]
                    if seed==61583 or (mode=="historical" and (group!="train" or seed not in splits(True)["train"])) or (mode=="short" and seed not in SHORT[group]):raise ValueError("Different split")
                    job=jobs.setdefault((mode,seed,sec if mode=="short" else -1),{})
                    if fr in job:raise ValueError("Repeated physical choice")
                    job[fr]=q
                count=0
                with file.open("w") as sink:
                    for (mode,seed,sec),t in jobs.items():
                        pos=0
                        if mode=="historical":
                            folder=historical/str(seed);src=tapes/f"{seed}-source.jsonl";card=json.loads((folder/"receipt.json").read_text())
                            if card["source"]!=sha(src) or card["cases"]!=sha(folder/"cases.jsonl") or card["partial"] or card["returning"]:raise ValueError("Unverified original source")
                            old={q["frame"]:q["returns"] for q in json.loads((folder/"returns.json").read_text())};rows=[]
                            for l in src.open():
                                r=json.loads(l);rows.append((r["frame"],r["command"],r["odo"],r["bus"]))
                                if r["frame"]>=max(t):break
                            pg.evaluate("v=>rec.resetTrial(v)",dict(seed=seed,station=0))
                        else:
                            folder=short/str(seed)/str(sec);card=json.loads((folder/"receipt.json").read_text());cf=folder/"cases.jsonl"
                            if card["seed"]!=seed or card["mode"]!="entry" or card["section"]!=sec or card["cases"]!=sha(cf) or card["source"]!=sha(folder/"source-controls.json"):raise ValueError("Unverified short section")
                            ctl=json.loads((folder/"source-controls.json").read_text());old={}
                            original={r["input"]["frame"]:r for l in cf.open() if (r:=json.loads(l))}
                            start=dict(seed=seed,station=SHORT["sites"][sec//2][0],index=sec//2,mode="entry")
                            pg.evaluate("j=>rec.resetTrial(j)",start);w=pg.evaluate("j=>rec.scoutOpportunities(j)",start)
                            if w["controls"]!=ctl or w["windows"]!=card["windows"]:raise ValueError("Different independently scouted traffic")
                        for fr,case in sorted(t.items()):
                            idx=fr//12
                            while pos<idx:
                                end=min(idx,pos+90)
                                if mode=="short":pg.evaluate(SKIP,ctl[pos:end])
                                else:pg.evaluate(REPLAY,[[rows[j][0],rows[j][1],rows[j+1][2]] for j in range(pos,end)])
                                pos=end
                            i=case["input"]
                            if mode=="historical":
                                # Peek at the live instrument buffer without consuming it; replay consumes it below.
                                if not equal_bus(rows[idx][3],pg.evaluate("rec.trialState().samples")):raise ValueError("Changed wheel clock")
                                raw=old[fr]
                            else:
                                pg.evaluate("f=>rec.verifyOpportunity(f)",fr)
                                orig=original[fr]
                                if orig["input"]["pixels"]!=i["pixels"] or hashlib.sha256(json.dumps(pg.evaluate("rec.trialState().samples"),sort_keys=True).encode()).hexdigest()!=orig["audit"]["wheel"]:raise ValueError("Different short photograph or synchronized instruments")
                                side=next(iter(case["target"]["arms"]));raw={side:json.loads((folder/f"{fr:07d}.outcomes.json").read_text())}
                            if set(raw)!=set(case["target"]["arms"]):raise ValueError("Different measured alternatives")
                            for k,v in raw.items():
                                for role,action in (("keep","stay"),("shift","shift")):
                                    a=case["target"]["arms"][k][role];q=v["arms"][action]
                                    if not a["valid"] or q["mid"]!=a["mid"] or q["endM"]!=a["end"]:raise ValueError("Different registered distance label")
                            c=measure(pg,fr,raw)
                            sink.write(json.dumps(dict(seed=seed,section=i["section"],frame=fr,pixels=i["pixels"],arms=c),allow_nan=False)+"\n");count+=1
                        print(mode,seed,sec,len(t),flush=True)
                receipt.write_text(json.dumps(dict(cases=count,source=sha(source),clocks=sha(file)),indent=2))
        finally:b.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("previous","tapes","historical","short","out"):p.add_argument(k,type=Path)
    p.add_argument("--url",required=True);run(**vars(p.parse_args()))
