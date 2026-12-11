"""Physically replay an actual student's first discretionary pass and compare its two legal continuations."""
import argparse,copy,gzip,hashlib,io,json,random,struct,zlib
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
from camera_tape_replay import RENDERED_REPLAY
from checked_lane_returns import result
from collect_fresh_choices import CollectionPolicy
from collect_recorded_maneuvers import PreviousControl,equal_bus
from demonstration_seeds import splits
from drivers.local_vision.inertial_calibration import CalibratedGyro
from drivers.local_vision.direct_policy import queue_hold
from drivers.local_vision.passing_horizon import describe


def images(path):
    # Read complete, finalized entries in a live stored ZIP without modifying the writer.
    with path.open("rb") as f:
        while True:
            header=f.read(30)
            if len(header)!=30 or header[:4]!=b"PK\x03\x04":return
            _,vers,flags,method,_,_,crc,size,raw,n,e=struct.unpack("<4s5H3I2H",header)
            if method or flags&9 or size!=raw:raise ValueError("Expected ordinary, unencrypted stored camera evidence")
            name=f.read(n).decode();f.read(e);data=f.read(size)
            if len(data)!=size:return
            if zlib.crc32(data)&0xffffffff!=crc:raise ValueError("Corrupt camera entry")
            yield name,data


def run(part,sensor,out,url):
    with part.with_suffix(".jsonl").open() as f:
        rows=[]
        for line in f:
            if not line.endswith("\n"):break
            r=json.loads(line);rows.append(r)
            di=r["decisionInterval"];maneuver=di["maneuver"]
            if di["modelCalled"] and maneuver in ("change_right","change_left") and r["modelInput"]["feasiblePaths"][maneuver].get("overtake"):break
        else:raise ValueError("No original native passing decision")
    orig=rows[-1];seed=orig["operator"]["trafficSeed"];fr=orig["observationFrame"];side=1 if maneuver=="change_right" else -1
    if seed not in splits(True)["train"] or not orig["decisionInterval"]["modelCalled"] or "overtake" not in orig["modelInput"]["feasiblePaths"].get(maneuver,{}):raise ValueError("Independent model-selected pass required")
    out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page(viewport={"width":1600,"height":900});pg.route("**/native-pass-witness",lambda route:route.fulfill(content_type="text/html",body="<canvas></canvas>"))
            pg.goto(url.rstrip("/")+"/native-pass-witness");nav=pg.evaluate("async seed=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,captureTicks:24,trafficDensity:'moderate',seed});return rec.itinerary}",seed)
            p=CollectionPolicy(nav,random.Random(seed));p.model=PreviousControl();p.decision_input_schema="road";p.harness.inertial_calibration=CalibratedGyro(sensor)
            captured={};p.observe_planning_input=lambda s,q,sc,o,g,changing,im:captured.update(image=im.copy())
            parts=images(part.with_suffix(".inputs.zip"));hold=False
            for r in rows:
                f=r["observationFrame"];name,rgb=next(parts)
                if name!=f"{f:07d}.jpg" or hashlib.sha256(rgb).hexdigest()!=r["inputSHA256"]:raise ValueError("Source camera mismatch")
                real=pg.evaluate('rec.observe()')
                if not equal_bus(real['samples'],r['samples']):raise ValueError("Different simulated car movement")
                if f==fr:
                    if len(rows)>1:p.restore(rows[-2]["plannerState"])
                    p.queue_hold=hold;cmd,_,_,rr=p.decide(rgb,r["samples"])
                    if rr["modelViewSHA256"]!=r["modelViewSHA256"] or rr["modelInput"]!=r["modelInput"] or rr["modelQuery"]!=r["modelQuery"]:raise ValueError("Source D1 input failed to reproduce")
                    break
                packet=p.harness.observe(rgb,r["samples"]);v=max(0,packet['vehicle']['wheelSpeedMps']);vis=packet['vision']
                hold=queue_hold(hold,vis["frontGapM"],v,max(0,v-vis["closingMps"]) if vis["closingMps"] is not None else 0.)
                p.harness.applied_rack_request=450*r["command"]["steer"]
                info=pg.evaluate('c=>rec.trialStep(c).info',r["command"]);op=r["operator"]
                if info["frame"]!=op["frame"] or abs(info["odometerM"]-op["odometerM"])>1.e-6 or info['contacts']['contacts'] or info['collisions']:raise ValueError("Physical source diverged")
            raw=pg.evaluate("j=>rec.measureGapPreparation(j)",dict(seed=seed,frame=fr,station=orig["observation"]["routeEstimate"]["stationM"],side=side,study="checkedLane"))
            if raw.get("excluded") or not raw["repeated"]:raise ValueError("Native physical witness excluded: "+str(raw))
            image=captured['image'];img=out/f"{seed}-{fr}.png";image.save(img);state=copy.deepcopy(orig["modelInput"]);query=copy.deepcopy(orig["modelQuery"])
            plans={z['name']:z for z in orig['roadScene']['plans'] if z['allowed']}
            if describe(state,query,plans,p.harness.route)!=1:raise ValueError("No prospective native lane annotation")
            a,b0=map(result,(raw['arms']['stay'],raw['arms']['shift']));ds=None
            if a["valid"] and b0["valid"]:
                a1,a2=b0["mid"]-a["mid"],b0["end"]-a["end"];ds=min(a1,a2) if min(a1,a2)>0 else max(a1,a2) if max(a1,a2)<0 else 0.
            i=dict(seed=seed,frame=fr,section=fr,menu=list(state["feasiblePaths"]),state=state,query=query,pixels=orig["modelViewSHA256"],image=img.name)
            row=dict(input=i,target=dict(arms={maneuver:dict(keep=a,shift=b0,delta=ds)}))
            (out/"case.json").write_text(json.dumps(row,allow_nan=False))
            (out/"comparison.json").write_text(json.dumps(dict(physical=raw,originalChoice=maneuver,pixelSHA256=orig["modelViewSHA256"],rawCameraSHA256=orig["inputSHA256"],newContext=state["feasiblePaths"][maneuver]["passingLane"],observedNativeControlPrefix=len(rows)-1),indent=2))
            print(i["seed"],fr,i['state']['feasiblePaths'][maneuver]["passingLane"],ds,flush=True)
        finally:b.close()
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("part","sensor","out"):ap.add_argument(k,type=Path)
    ap.add_argument("--url",required=True);run(**vars(ap.parse_args()))
