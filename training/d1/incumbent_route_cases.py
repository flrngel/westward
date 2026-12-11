"""Reobserve the original D1 driving policy throughout independently placed approach windows."""
import argparse,base64,gzip,hashlib,json
from pathlib import Path

import cv2
from playwright.sync_api import sync_playwright
from incumbent_pass_cases import CameraSampler,THROUGH,check_arm,sha
from drivers.local_vision.memory_pressure import require_headroom

# Disjoint from the bridge sampler, the two physical transfer drives and the scored commute.
ROUTE_GROUPS={"train":(351007,351017,351029,351047,351061,351077),
              "validation":(353017,353039),"test":(357031,357047)}
STATIONS=(32,680,1400,2360,9780,13935)


def section(pg,source,out,seed,idx,prospective=False):
    sec=2*idx;family=source/str(seed)/str(sec);old=json.loads((family/"receipt.json").read_text())
    old_cmd=family/"source-controls.json";root=out/str(seed)/str(sec);root.mkdir(parents=True,exist_ok=True)
    card=root/"receipt.json";path=root/"cases.jsonl";tape=root/"drive.jsonl.gz"
    if (old["mode"]!="entry" or old["section"]!=sec or old["seed"]!=seed or old["station"]!=STATIONS[idx]
            or old["source"]!=sha(old_cmd) or (old["windows"] and not old["sourceValid"])):
        raise ValueError("Unexpected recorded placement")
    if card.exists():
        c=json.loads(card.read_text())
        if bool(c.get("prospective"))!=prospective or c["source"]!=old["source"] or c["cases"]!=sha(path) or c["tape"]!=sha(tape):raise ValueError("Changed source")
        return
    times=old["windows"];matched=sites=0;done=set();k=-1
    with gzip.open(tape,"wt") as log,path.open("w") as sink:
        if times:
            job=dict(seed=seed,index=idx,mode="entry",station=STATIONS[idx])
            nav=pg.evaluate("j=>rec.resetTrial(j)",job);scout=pg.evaluate("j=>rec.scoutOpportunities(j)",job)
            commands=json.loads(old_cmd.read_text())
            if commands!=scout["controls"] or times!=scout["windows"] or not scout["sourceValid"]:
                raise ValueError("Different independent physics placement")
            sampler=CameraSampler(nav);sampler.planner.compare_visible_lanes=prospective;sampler.passing_lane_horizon=not prospective;stop=min(len(commands),times[-1]["at"]+26)
            for k,(at,cmd) in enumerate(commands[:stop]):
                if at!=k*12:raise ValueError("Skipped recorded commands")
                if k%35==0:require_headroom()
                o=pg.evaluate("rec.observe()");pic=base64.b64decode(o["jpeg"]);bus=o["samples"]
                sampler.model.image=None;_,_,_,r=sampler.decide(pic,bus);state=r["modelInput"];menu=state["feasiblePaths"]
                rawhash=hashlib.sha256(pic).hexdigest();log.write(json.dumps(dict(frame=at,camera=rawhash,instruments=bus,applied=cmd))+"\n")
                for j,w in enumerate(times):
                    side=w["side"];n="change_right" if side==1 else "change_left"
                    if (j in done or not w["at"]<=k<w["at"]+26 or not r["decisionInterval"]["modelCalled"] or
                        "passingLane" not in menu.get(n,{}) or (prospective and "observedTraffic" not in menu[n]) or not any(v in menu for v in THROUGH) or sampler.planner.change_from is not None):
                        continue
                    pg.evaluate("f=>rec.verifyOpportunity(f)",at);sites+=1
                    arg=dict(seed=seed,frame=at,station=r["observation"]["routeEstimate"]["stationM"],side=side,study="checkedLane",arrivalTimes=True)
                    q=pg.evaluate("j=>rec.measureGapPreparation(j)",arg)
                    if q.get("excluded"):continue
                    if not q["repeated"] or q["frame"]!=at or q["side"]!=side:raise ValueError("Unmatched physical return")
                    im=sampler.model.image;h=hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                    if h!=r["modelViewSHA256"]:raise ValueError("Different D1 image")
                    image=root/f"{at:07d}.png";im.save(image);z=root/f"{at:07d}-{n}.json";z.write_text(json.dumps(q,allow_nan=False))
                    safe=all(check_arm(a) for a in q["arms"].values());matched+=int(safe);done.add(j)
                    i=dict(state=state,query=r["modelQuery"],menu=list(menu),pixels=h,image=str(image.relative_to(out)))
                    sink.write(json.dumps(dict(seed=seed,frame=at,side=n,input=i,physical=sha(z),valid=safe,windshield=rawhash),allow_nan=False)+"\n")
                sampler.harness.applied_rack_request=450*cmd["steer"]
                st=pg.evaluate("""c=>{const {info:i}=rec.trialStep(c);return [i.frame,i.collisions,i.contacts.contacts,i.contacts.peopleHit,i.disabled,i.motion!=='road',i.signalCrossings.some(a=>a.aspect==='red')]}""",cmd)
                if st[0]!=at+12 or any(st[1:]):raise ValueError("Incident in independently replayed placement")
                if len(done)==len(times):break
    receipt=dict(seed=seed,section=sec,prospective=prospective,station=STATIONS[idx],source=old["source"],steps=k+1,windows=len(times),registered=sites,matched=matched,cases=sha(path),tape=sha(tape))
    card.write_text(json.dumps(receipt,indent=2));print(seed,sec,len(times),matched,flush=True)


def run(source,out,seed,url,prospective=False):
    if not any(seed in v for v in ROUTE_GROUPS.values()):raise ValueError("Unregistered traffic")
    cv2.setNumThreads(1)
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page(viewport={"width":1600,"height":900});pg.route("**/original-route-training",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"));pg.goto(url.rstrip("/")+"/original-route-training")
            pg.evaluate("""async seed=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})}""",seed)
            for idx in range(len(STATIONS)):section(pg,source,out,seed,idx,prospective)
        finally:b.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","out"):p.add_argument(k,type=Path)
    p.add_argument("--prospective",action="store_true");p.add_argument("--seed",type=int,required=True);p.add_argument("--url",required=True);run(**vars(p.parse_args()))
