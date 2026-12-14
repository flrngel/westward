"""Replay the source browser motor controls and collect detached vehicle poses on every camera tick."""
import argparse,hashlib,itertools,gzip,json
from pathlib import Path
from playwright.sync_api import sync_playwright

RUN="""items=>{
 function equal(a,b){if(typeof a==='number'&&typeof b==='number')return Math.abs(a-b)<1e-5;if(a===b)return true;if(!a||!b||typeof a!=='object'||typeof b!=='object')return false;return Object.keys(a).length===Object.keys(b).length&&Object.keys(a).every(k=>equal(a[k],b[k]))}
 let rows=[],anchor=null;
 for(const q of items){const p=rec.trainingTrafficPose(),b=rec.takeTrainingInstruments(),state=rec.trialState();
  const failure=p.frame!==q.frame?'frame':!equal(b,q.bus)?'wheel or IMU':!equal(odo,q.odo)?'odometer':!equal(state.remainingM,q.remaining)?'route distance':q.source&&!equal(q.source,state.traffic.actors)?'surrounding traffic':null;
  if(failure)return {rows,anchor,error:[q.frame,failure]};if(q.source)anchor=q.frame;
  const {info:i}=rec.trialStep(q.command);if(i.frame!==q.frame+12||i.motion!=='road'||i.disabled||i.collisions||i.contacts.contacts||i.contacts.peopleHit||i.signalCrossings.some(a=>a.aspect==='red'))return {rows,anchor,error:[q.frame,'unsafe']};
  window.odo=i.odometerM;rows.push(p);
 }return {rows,anchor,error:null}
}"""
def run(root,out,url):
    out.mkdir(parents=True,exist_ok=True)
    with sync_playwright()as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page();pg.route("**/all-camera-poses",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"));pg.goto(url.rstrip("/")+"/all-camera-poses")
            for seed in (8421,11003,152003,152009,17389,29443):
                cap=out/f"{seed}.json";tape=root/f"{seed}-source.jsonl";rc=json.loads((root/f"{seed}-browser-receipt.json").read_text())
                with tape.open("rb")as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
                if rc["sourceTapeSHA256"]!=sha or rc["seed"]!=seed or rc["incident"] or not rc["reachedGoal"] or any(rc["actualEnd"][4:]):raise ValueError("Unverified demonstration")
                if cap.exists() and json.loads(cap.read_text())["source"]==sha:continue
                if seed==8421 or not pg.evaluate("'rec' in window"):pg.evaluate("""async seed=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})}""",seed)
                pg.evaluate("seed=>{window.odo=0;rec.resetTrial({seed,station:0})}",seed)
                anchor=-1;count=0;error=None;last=-1
                with tape.open()as stream,gzip.open(out/f"{seed}.jsonl.gz","wt",compresslevel=2)as sink:
                    while lines:=list(itertools.islice(stream,40)):
                        items=[json.loads(l) for l in lines];z=pg.evaluate(RUN,items)
                        for p in z["rows"]:
                            if p["frame"]!=12*count:raise ValueError("Detached pose skipped a camera tick")
                            sink.write(json.dumps(p,separators=(",",":"))+"\n");last=p["frame"];count+=1
                        if z["anchor"] is not None:anchor=z["anchor"]
                        if z["error"]:error=z["error"];break
                q=dict(seed=seed,source=sha,complete=error is None,rows=count,lastTrafficAnchor=anchor,verifiedThrough=last if error is None else min(anchor,last),error=error)
                cap.write_text(json.dumps(q,indent=2));print(q,flush=True)
        finally:b.close()
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("out",type=Path);p.add_argument("--url",required=True);run(**vars(p.parse_args()))
