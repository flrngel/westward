"""Replay a complete original D1 training drive to label traffic without using the scored drive."""
import argparse,gzip,hashlib,itertools,json
from pathlib import Path
from playwright.sync_api import sync_playwright

STEP="""items=>{
 const equal=(a,b)=>typeof a==='number'&&typeof b==='number'?Math.abs(a-b)<1e-5:
  a===b||!!a&&!!b&&typeof a==='object'&&typeof b==='object'&&Object.keys(a).length===Object.keys(b).length&&Object.keys(a).every(k=>equal(a[k],b[k]));
 let all=[],rep=0;
 for(const x of items){
  const p=rec.trainingTrafficPose(),bus=rec.takeTrainingInstruments();
  if(p.frame!==x.frame||!equal(bus,x.bus))throw Error('Inconsistent native instruments at '+p.frame);
  if(x.actors){if(!equal(rec.trialState().traffic.actors,x.actors))throw Error('Inconsistent surrounding traffic at '+p.frame);rep++;}
  const {info:i}=rec.trialStep(x.command);
  if(i.frame!==x.end||!equal(i.odometerM,x.odo)||!equal(i.remainingM,x.remaining)||!equal(i.collisions,x.collisions)||!equal(i.contacts.contacts,x.contacts))throw Error('Inconsistent physical control at '+p.frame);
  all.push(p);
 }return {all,rep};
}"""
def run(source,out,url,section=False):
    rc=json.loads(source.with_suffix(".result.json").read_text());seed=rc["seed"]
    if rc["routeIndex"]!=2 or rc["trafficDensity"]!="moderate" or rc["startFrame"] or rc["branchedFrom"]:raise ValueError("Expected an independent original drive")
    if section:
        registered={439031:0,367021:0,481091:3900}
        if seed not in registered or rc["routeStartM"]!=registered[seed] or rc["policyRevision"]!="99f6b7b041a515b1d132b2c5c6e5c626711afe8fa1d52334b816eb9302c6c430":
            raise ValueError("Unregistered camera section")
    elif seed!=11003 or rc["routeStartM"] or not rc["final"]["atGoal"]:raise ValueError("Expected a complete independent original training drive")
    out.mkdir(exist_ok=True,parents=True)
    with source.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
    count=anchors=0
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page();pg.route("**/native-body-poses",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"));pg.goto(url.rstrip("/")+"/native-body-poses")
            pg.evaluate("""async ([seed,station])=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station})}""",[seed,rc["routeStartM"]])
            with source.open()as f,gzip.open(out/f"{seed}.partial.gz","wt",compresslevel=2)as sink:
                while lines:=list(itertools.islice(f,60)):
                    items=[]
                    for l in lines:
                        r=json.loads(l);a=r["operator"];ref=r.get("operatorReference")
                        if r["decisionInterval"]["authority"]not in ("model","guard")or(ref and ref["frame"]!=r["observationFrame"]):raise ValueError("Unverified or intervened policy")
                        items.append(dict(frame=r["observationFrame"],end=a["frame"],bus=r["samples"],actors=ref["actors"] if ref else None,command=r["command"],odo=a["odometerM"],remaining=a["remainingM"],collisions=a["collisions"],contacts=a["contacts"]["contacts"]))
                    z=pg.evaluate(STEP,items);anchors+=z["rep"]
                    for p in z["all"]:
                        if p["frame"]!=count*12:raise ValueError("Missing traffic exposure")
                        sink.write(json.dumps(p,separators=(",",":"))+"\n");count+=1
        finally:b.close()
    if count!=rc["controlTicks"] or not anchors:raise ValueError("Incomplete training traffic")
    (out/f"{seed}.partial.gz").replace(out/f"{seed}.jsonl.gz")
    v=dict(seed=seed,source=digest,ticks=count,verifiedTrafficAnchors=anchors,complete=True);(out/f"{seed}.json").write_text(json.dumps(v,indent=2));print(v)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("out",type=Path);p.add_argument("--url",required=True);p.add_argument("--section",action="store_true");run(**vars(p.parse_args()))
