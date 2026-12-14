"""Measure the value of waiting versus aborting on actual photographed blocked merges."""
import argparse,gzip,hashlib,io,json
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
from camera_tape_replay import RENDERED_REPLAY
from collect_commitment_returns import observe
from collect_recorded_maneuvers import equal_bus
from demonstration_seeds import SEEDS
from drivers.local_vision.recovery_control import maneuver_command
from drivers.local_vision.merge_recovery import describe
from teacher_queue_returns import sha


def clean(r):
    end=r.get("after") or {}
    return bool(end and not r["bad"] and not end.get("invalid") and (r["frames"]==5400 or r["arrived"])
                and not any(end.get(k) for k in ("off","red","collisions","contacts","disabled")))


def value(arms):
    difference=[];times=[]
    for k in ("2","8"):
        a,b=arms[k]["yield"],arms[k]["abort_change"]
        if not clean(a) or not clean(b):return None
        if a["firstMark"]!=b["firstMark"]:raise ValueError("Branches do not share the physical milestone")
        shared=min(len(a["milestones"]),len(b["milestones"]))
        delta=sum(a["milestones"][j]-b["milestones"][j] for j in range(shared))/max(1,shared)
        times.append(delta);difference.append(b["progressM"]-a["progressM"])
    # A signed advantage must survive both initial commitment lengths.
    if min(difference)>6 and min(times)>=0:return min(difference)
    if max(difference)<-6 and max(times)<=0:return max(difference)
    return 0.


def collect(photos,tapes,out,seed,url,transition=False):
    if seed not in SEEDS:raise ValueError("Independent physical splits only")
    root=photos/str(seed);dst=out/str(seed);dst.mkdir(parents=True,exist_ok=True)
    src=tapes/f"{seed}-source.jsonl";cams=root/'camera-choices.jsonl.gz';cf=dst/'cases.jsonl';receipt=dst/'receipt.json'
    card=json.loads((root/'complete.json').read_text());base=json.loads((tapes/f'{seed}-browser-receipt.json').read_text())
    if not(base["reachedGoal"] and not base["incident"] and card["source"]==base["sourceTapeSHA256"]==sha(src)):raise ValueError("Source not independently verified")
    if receipt.exists():
        if json.loads(receipt.read_text())["cases"]!=sha(cf) or bool(json.loads(receipt.read_text()).get('transition'))!=transition:raise ValueError("Modified recovery data")
        return
    rows=[(r['frame'],r['command'],r['bus'],r['odo']) for l in src.open() if (r:=json.loads(l))]
    allphotos=set();chosen=[];last=-1000;digest=hashlib.sha256()
    for l in gzip.open(cams,'rt'):
        digest.update(l.encode());q=json.loads(l);fr=q['frame'];allphotos.add(fr);s=q['state'];menu=s['feasiblePaths']
        if not s['road'].get('merge') or set(menu)!={'yield','abort_change'} or fr-last<48 or not s['temporal']['trigger'] or s['vehicle']['gear']!='D':continue
        chosen.append(q);last=fr
    if digest.hexdigest()!=card['cameraArchive']['sha256'] or len(allphotos)!=card['cameraArchive']['count']:raise ValueError('Changed archived decision inputs')
    counts=dict(scheduled=len(chosen),cameraMismatch=0,accepted=0,signed=0)
    with cf.open('w') as sink,sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',args=['--use-angle=metal'])
        try:
            pg=browser.new_page(viewport={'width':1600,'height':900});pg.route('**/recovery-returns',lambda r:r.fulfill(content_type='text/html',body='<canvas></canvas>'));pg.goto(url.rstrip('/')+'/recovery-returns')
            pg.evaluate("""async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station:0})}""",seed)
            k=0;consumed=-1
            for q in chosen:
                fr=q['frame'];ix=fr//12
                while k<ix:
                    e=min(ix,k+90);pg.evaluate(RENDERED_REPLAY,[[rows[j][0],rows[j][1],rows[j+1][3],rows[j][0] in allphotos and rows[j][0]!=consumed] for j in range(k,e)]);k=e
                rgb,bus=observe(pg);consumed=fr
                if not equal_bus(bus,rows[ix][2]):raise ValueError("Changed instruments")
                with Image.open(root/q["image"]) as im,Image.open(io.BytesIO(rgb)) as raw:
                    if hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()!=q['pixels']:raise ValueError("Changed D1 camera input")
                    if im.crop((0,48,624,312)).convert('RGB').tobytes()!=raw.convert('RGB').resize((624,264),Image.Resampling.BILINEAR).tobytes():
                        counts['cameraMismatch']+=1;continue
                obs=q['observation'];sc=q['scene'];plans={v['name']:v for v in sc['plans']};opts={n:plans[n] for n in ('yield','abort_change')};s=q['state'];query=q['query']
                desired=plans['yield']['targetLaneSide'];original=plans['abort_change']['targetLaneSide']
                if desired==original:raise ValueError("Recovery has no recorded lane target")
                describe(s,query,opts,original,desired)
                job=dict(type='teacher_wait',seed=seed,frame=fr,station=obs['routeEstimate']['stationM'],returnSeconds=90,
                    actions={n:maneuver_command(n,v,obs['vehicle'],obs['vision'],obs['routeEstimate'],sc,obs['surround']['cornerHazard']) for n,v in opts.items()},
                    wanted={n:v['targetMps'] for n,v in opts.items()},tape=[z[1] for z in rows[ix:ix+8]],odo=[z[3] for z in rows[ix+1:ix+9]])
                if transition:job.update(recoveryStudy=True,originalSide=original,intendedSide=desired)
                physical=pg.evaluate('j=>rec.measureTeacherWait(j)',job)
                if transition:
                    if physical.get('excluded'):
                        counts['outsideLegalPair']=counts.get('outsideLegalPair',0)+1;continue
                    if not physical.get('repeated'):raise ValueError('Missing repeated original traffic')
                    arms=physical['runs']
                else:arms=physical
                d=value(arms)
                (dst/f'{fr}.json').write_text(json.dumps(dict(job=job,runs=arms),allow_nan=False))
                if d is None:continue
                i=dict(seed=seed,frame=fr,section=fr//600,state=s,query=query,menu=list(s['feasiblePaths']),image=str(Path(str(seed))/q['image']),pixels=q['pixels'])
                sink.write(json.dumps(dict(input=i,target=dict(abortAdvantageM=d)),allow_nan=False)+'\n');counts['accepted']+=1;counts['signed']+=abs(d)>6
        finally:browser.close()
    receipt.write_text(json.dumps(dict(seed=seed,transition=transition,**counts,source=sha(src),camera=sha(cams),cases=sha(cf)),indent=2));print(seed,counts,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('photos','tapes','out'):p.add_argument(n,type=Path)
    p.add_argument('--transition',action='store_true');p.add_argument('--seed',required=True,type=int);p.add_argument('--url',required=True);collect(**vars(p.parse_args()))
