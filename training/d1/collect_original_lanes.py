"""Follow verified physical placements and sample all actual D1 pass observations in six route sections."""
import argparse,base64,gzip,hashlib,json
from pathlib import Path
import cv2
from playwright.sync_api import sync_playwright
from incumbent_pass_cases import CameraSampler,THROUGH,check_arm,sha
from drivers.local_vision.memory_pressure import require_headroom

GROUPS={"train":(361003,361019,361037,361051),"validation":(363017,363029),"test":(367043,)}
STATIONS=(146,5252,10930,12203,3100,775)


def section(pg,archive,out,seed,index):
    sec=2*index;old=archive/str(seed)/str(sec);prev=json.loads((old/"receipt.json").read_text())
    ctl=old/"source-controls.json";cmds=json.loads(ctl.read_text())
    if prev["seed"]!=seed or prev["station"]!=STATIONS[index] or prev["source"]!=sha(ctl):raise ValueError("Different placement")
    p=out/str(seed)/str(sec);p.mkdir(parents=True,exist_ok=True)
    card=p/"receipt.json";cf=p/"cases.jsonl";df=p/"drive.jsonl.gz"
    if card.exists():
        a=json.loads(card.read_text())
        if a["cases"]!=sha(cf) or a["tape"]!=sha(df) or a["source"]!=prev["source"]:raise ValueError("Different recorded cameras")
        return
    q=dict(seed=seed,station=STATIONS[index],index=index,mode="entry");nav=pg.evaluate("j=>rec.resetTrial(j)",q)
    scout=pg.evaluate("j=>rec.scoutOpportunities(j)",q)
    if scout["controls"]!=cmds or scout["windows"]!=prev["windows"] or scout["sourceValid"]!=prev["sourceValid"]:raise ValueError("Cannot re-create physical source")
    policy=CameraSampler(nav);policy.passing_lane_horizon=False;last={};seen=set();sites=matched=ticks=0;end="source end"
    with cf.open("w") as sink,gzip.open(df,"wt") as td:
        for k,(fr,c) in enumerate(cmds):
            if fr!=k*12:raise ValueError("Skipped controls")
            if k%40==0:require_headroom()
            o=pg.evaluate("rec.observe()");raw=base64.b64decode(o["jpeg"]);bus=o["samples"];policy.model.image=None
            _,_,_,obs=policy.decide(raw,bus);state=obs["modelInput"];menu=state["feasiblePaths"];geometry=obs["onboardPassGeometry"]
            h=hashlib.sha256(raw).hexdigest();td.write(json.dumps(dict(frame=fr,camera=h,bus=bus,applied=c))+"\n")
            for n,lane in geometry.items():
                gap=fr-last.get(n,-999);last[n]=fr
                if gap>=120:seen.discard(n)
                if fr<240 or n in seen or not obs["decisionInterval"]["modelCalled"] or not any(t in menu for t in THROUGH):continue
                seen.add(n);side=-1 if n=="change_left" else 1
                arg=dict(seed=seed,frame=fr,station=obs["observation"]["routeEstimate"]["stationM"],side=side,study="checkedLane",arrivalTimes=True)
                phys=pg.evaluate("j=>rec.measureGapPreparation(j)",arg);sites+=1
                if phys.get("excluded"):continue
                if not phys["repeated"] or phys["frame"]!=fr or phys["side"]!=side:raise ValueError("Unmatched physical outcomes")
                im=policy.model.image;image=p/f"{fr:07d}.png";z=p/f"{fr:07d}-{n}.json";idx=hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                if idx!=obs["modelViewSHA256"]:raise ValueError("Unmatched camera input")
                im.save(image);z.write_text(json.dumps(phys,allow_nan=False));good=all(check_arm(a) for a in phys["arms"].values());matched+=int(good)
                inp=dict(state=state,query=obs["modelQuery"],menu=list(menu),pixels=idx,image=str(image.relative_to(out)))
                sink.write(json.dumps(dict(seed=seed,section=sec,frame=fr,side=n,input=inp,geometry=lane,windshield=h,physical=sha(z),valid=good),allow_nan=False)+"\n")
            policy.harness.applied_rack_request=450*c["steer"]
            st=pg.evaluate("""c=>{const {info:i}=rec.trialStep(c);return [i.frame,i.collisions,i.contacts.contacts,i.contacts.peopleHit,i.disabled,i.motion!=='road',i.signalCrossings.some(a=>a.aspect==='red')]}""",c)
            if st[0]!=fr+12:raise ValueError("Unexpected original controls")
            ticks+=1
            if any(st[1:]):
                if prev["sourceValid"]:raise ValueError("Originally clean source diverged")
                end="source incident";break
            if sites>=4:end="four distinct opportunities";break
    a=dict(seed=seed,section=sec,station=STATIONS[index],ticks=ticks,available=len(cmds),registered=sites,matched=matched,end=end,source=prev["source"],tape=sha(df),cases=sha(cf));card.write_text(json.dumps(a,indent=2));print(seed,sec,sites,matched,flush=True)


def run(archive,out,seed,url):
    if not any(seed in a for a in GROUPS.values()):raise ValueError("Unregistered camera traffic")
    cv2.setNumThreads(1)
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page(viewport={"width":1600,"height":900});pg.route("**/camera-sections",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"));pg.goto(url.rstrip("/")+"/camera-sections")
            pg.evaluate("""async seed=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})}""",seed)
            for k in range(len(STATIONS)):section(pg,archive,out,seed,k)
        finally:b.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","out"):p.add_argument(k,type=Path)
    p.add_argument("--seed",required=True,type=int);p.add_argument("--url",required=True);run(**vars(p.parse_args()))
