"""Photograph physically labelled return placements with the same production sensor stack."""
import argparse,base64,gzip,hashlib,json,math
from pathlib import Path
from playwright.sync_api import sync_playwright
from drivers.local_vision.sensor_harness import SensorHarness
from drivers.local_vision.receiver_evidence import observe
from drivers.local_vision.memory_pressure import require_headroom
def equal(a,b):
    if isinstance(a,list) and isinstance(b,list):return len(a)==len(b)and all(equal(x,y)for x,y in zip(a,b))
    if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys()and all(equal(a[k],b[k])for k in a)
    if isinstance(a,(int,float))and isinstance(b,(int,float)):return math.isclose(a,b,abs_tol=1e-5,rel_tol=0)
    return a==b
def run(root,out,url):
    cases=[p for p in sorted(root.glob("*.json"))if not p.name.endswith("witness.json")];out.mkdir(parents=True,exist_ok=True)
    with sync_playwright()as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            page=b.new_page();page.route("**/photographed-return",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"));page.goto(url.rstrip("/")+"/photographed-return")
            for p in cases:
                rec=json.loads(p.read_text());seed=rec["seed"];at=rec["at"]
                if seed==61583:raise ValueError("Scored traffic is forbidden")
                if not at:continue
                target=out/p.name;w=json.loads(p.with_suffix(".witness.json").read_text());z=p.with_suffix(".tape.gz")
                if w['source']!=rec['sha'] or hashlib.sha256(z.read_bytes()).hexdigest()!=rec['sha']:raise ValueError("Different paired physical source")
                if target.exists()and json.loads(target.read_text())['source']==rec['sha']:continue
                t=json.loads(gzip.decompress(z.read_bytes()));nav=page.evaluate("""async ([seed,station])=>{if(!window.rec){const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})}return rec.resetTrial({seed,station})}""",[seed,rec['start']])
                h=SensorHarness(nav);recent=[];last=None;hh=t['history']
                for i in range(len(t["controls"])+1):
                    if i%40==0:require_headroom()
                    r=page.evaluate("rec.observe()");raw=base64.b64decode(r["jpeg"]);bus=r["samples"];ex=hh[0][3][:1] if not i else hh[i-1][3][1:] if i==1 else hh[i-1][3]
                    if not equal(bus,ex):raise ValueError(f"Wrong optical/IMU timing at {p.name} {i*12}")
                    ob=h.observe(raw,bus);entry=observe(h,ob);recent=(recent+[entry])[-6:];last=hashlib.sha256(raw).hexdigest()
                    if i==len(t["controls"]):break
                    fr,c=t['controls'][i];op=page.evaluate("c=>{const {info:i}=rec.trialStep(c);return [i.frame,i.odometerM,i.remainingM,i.collisions,i.contacts.contacts]}",c)
                    if fr!=12*i or not equal(op[:3],hh[i][:3])or any(op[3:]):raise ValueError(f"Wrong physical source at {p.name} {fr}")
                refs=page.evaluate("rec.trialState().traffic.actors")
                matched=equal(w["nearby"],refs)
                # Independently simulated traffic can diverge across JS engines.
                # In that case discard the original labels and remeasure BOTH arms
                # twice on the same browser state that produced the photographs.
                outcomes=rec["outcomes"] if matched else page.evaluate("job=>rec.measureLaneReturn(job)",at)
                if not outcomes.get("repeated") or outcomes.get("frame")!=at["frame"] or set(outcomes["results"])!={"1.25","2.2","3.4"}:
                    raise ValueError(f"Unverified receiving-lane placement at {p.name}")
                if not matched:
                    (out/(p.stem+".browser-proof")).write_text(json.dumps(dict(witness=refs,outcomes=outcomes),allow_nan=False))
                    if not equal(refs,page.evaluate("rec.trialState().traffic.actors")):raise ValueError("Traffic changed between photographic arms")
                target.write_text(json.dumps(dict(seed=seed,site=rec["site"],source=rec["sha"],frame=at["frame"],camera=last,originalTrafficMatched=matched,observations=recent,physical={k:dict(safe=v['ok'],settledS=v['settledAtS'],unsafeRear=v['unsafeRear']) for k,v in outcomes["results"].items()}),indent=2,allow_nan=False));print(seed,rec["site"],recent[-1],flush=True)
        finally:b.close()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--url',required=True);run(**vars(p.parse_args()))
