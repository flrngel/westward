"""Rebuild a promising clean training prefix, then drive its real traffic to a fresh finish."""
import argparse,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from demonstration_seeds import splits
from teacher_queue_returns import sha


STEP="""cc=>{let end;for(const [frame,c] of cc){rec.takeTrainingInstruments();const {info:i}=rec.trialStep(c);
 if(i.frame!==frame+12||i.collisions||i.contacts.contacts||i.contacts.peopleHit||i.disabled||i.motion!=='road'||i.signalCrossings.some(v=>v.aspect==='red'))throw Error('Unsafe instructor prefix '+frame);
 end={frame:i.frame,odometerM:i.odometerM,remainingM:i.remainingM};}return end;}"""


def run(reference,partial,out,url,seed,seconds,minimum_gain,mode):
    if seed not in splits(True)['train'] or seconds<=0 or seconds%5:raise ValueError("Independent training prefix at a recorded physical station required")
    base=reference/f'{seed}-source.jsonl';source=json.loads((reference/f'{seed}-browser-receipt.json').read_text());prev=json.loads((partial/'comparison.json').read_text())
    tape=partial/f'{seed}-controls.jsonl';cc=[json.loads(l) for l in tape.open()][:seconds*5]
    if (not source["reachedGoal"] or source["incident"] or prev['seed']!=seed or prev['source']!=source['sourceTapeSHA256'] or sha(base)!=prev['source'] or not prev['focused']['passed']
            or len(cc)!=seconds*5 or any(fr!=i*12 for i,(fr,c) in enumerate(cc))):raise ValueError("Wrong clean comparator or interrupted training source")
    ref=None
    for l in base.open():
        q=json.loads(l)
        if q['frame']==seconds*60:
            if q['source'] is None:raise ValueError("Physical reference station missing")
            ref=q;break
    if not ref:raise ValueError("Reference ended before the focus")
    out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel='chrome',args=['--use-angle=metal'])
        try:
            pg=b.new_page(viewport={'width':1600,'height':900});pg.route('**/complete-prefix',lambda r:r.fulfill(content_type='text/html',body='<canvas></canvas>'));pg.goto(url.rstrip('/')+'/complete-prefix')
            pg.evaluate("""async seed=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station:0});}""",seed)
            for i in range(0,len(cc),125):w=pg.evaluate(STEP,cc[i:i+125])
            if w['frame']!=ref['frame']:raise ValueError("Unlike physical clocks")
            gain=ref['remaining']-w['remainingM'];gate=dict(seconds=seconds,referenceRemainingM=ref['remaining'],candidateRemainingM=w['remainingM'],gainM=gain,passed=gain>=minimum_gain)
            (out/'focused.json').write_text(json.dumps(gate,indent=2));print(seed,gate,flush=True)
            if not gate['passed']:return
            pg.evaluate("async args=>{window.search=await rec.createDemonstrationSearch(...args)}",[seed,{'local':True,'queue':'queueOptions','original':False}[mode]])
            while True:
                res=pg.evaluate('search.advance()')
                if res['cycles']%6==0 or res['done']:print(seed,res['seconds'],res['station'],flush=True)
                if res['done'] or res['seconds']>=source['actualEnd'][0]/60:break
            suffix=pg.evaluate('search.result()')['controls'];joined=cc+suffix
            if any(fr!=i*12 for i,(fr,c) in enumerate(joined)):raise ValueError("Missing physical controls")
            (out/f'{seed}-controls.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in joined))
            (out/'comparison.json').write_text(json.dumps(dict(seed=seed,source=sha(base),prefix=sha(tape),prefixSeconds=seconds,
                focused=gate,search=res,originalSeconds=source['actualEnd'][0]/60,mode=mode),indent=2))
        finally:b.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('reference','partial','out'):p.add_argument(k,type=Path)
    for k in ('seed','seconds'):p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--url',required=True);p.add_argument('--mode',choices=('local','queue','original'),default='local');p.add_argument('--minimum-gain',type=float,default=75.)
    run(**vars(p.parse_args()))
