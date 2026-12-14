"""Compare rolling approaches to an actual blocked training junction from the same upstream traffic."""
import argparse,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from finish_instructor_prefix import STEP
from demonstration_seeds import splits
from teacher_queue_returns import sha

def read_prefix(path):
    cc=[json.loads(l) for l in path.open()]
    if any(fr!=12*i for i,(fr,c) in enumerate(cc)): raise ValueError('Discontinuous source')
    return cc

def apply(pg,controls):
    for i in range(0,len(controls),150):w=pg.evaluate(STEP,controls[i:i+150])
    return w

def run(source,verified,out,url,seed,start,check):
    if seed not in splits(True)['train'] or not 0<start<check-24 or check%4 or start%4:raise ValueError('Invalid training comparison')
    out.mkdir(exist_ok=True,parents=True)
    controls=source/f'{seed}-controls.jsonl';cc=read_prefix(controls)
    source_card=json.loads((source/'comparison.json').read_text())
    reference=verified/f'{seed}-source.jsonl';card=json.loads((verified/f'{seed}-browser-receipt.json').read_text())
    if source_card['seed']!=seed or not source_card['focused']['passed'] or source_card['source']!=sha(reference) or not card['reachedGoal'] or card['incident'] or len(cc)<check*5:raise ValueError('Unverified training tapes')
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel='chrome',args=['--use-angle=metal'])
        try:
            pg=b.new_page(viewport={'width':1600,'height':900})
            pg.route('**/upstream-traffic',lambda r:r.fulfill(content_type='text/html',body='<canvas></canvas>'))
            pg.goto(url.rstrip('/')+'/upstream-traffic')
            pg.evaluate("""async seed=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station:0});}""",seed)
            origin=apply(pg,cc[:start*5]);snap=pg.evaluate('rec.saveTrainingView()')
            ref=apply(pg,cc[start*5:check*5]);results=[]
            for pace in (40,25,15):
                pg.evaluate('id=>rec.restoreTrainingView(id)',snap)
                q=pg.evaluate('([s,v])=>rec.approachPaceExample(s,v,24)',[seed,pace])
                res=dict(mph=pace,clean=q['clean'])
                if q['clean']:
                    end=apply(pg,q['controls'])
                    if end['frame']!=q['frame'] or abs(end['remainingM']-q['remainingM'])>1e-6:raise ValueError('Approach tape did not reproduce')
                    pg.evaluate("async s=>{window.beam=await rec.createDemonstrationSearch(s,true)}",seed)
                    while True:
                        x=pg.evaluate('beam.advance()')
                        if x['done'] or x['seconds']>=check:break
                    tape=cc[:start*5]+q['controls']+pg.evaluate('beam.result()')['controls']
                    # The scan can overshoot the common clock by one planning interval. Compare
                    # actual pedals at that exact frame and verify them a second time before reuse.
                    pg.evaluate('id=>rec.restoreTrainingView(id)',snap)
                    if len(tape)>=check*5:
                        common=apply(pg,tape[start*5:check*5]);gain=ref['remainingM']-common['remainingM']
                        res.update(gainM=gain,remainingM=common['remainingM'],passed=gain>60)
                        (out/f'{pace}-prefix.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in tape[:check*5]))
                    else:res.update(passed=False,ended=x)
                results.append(res);print(res,flush=True)
                report=dict(seed=seed,start=start,check=check,sourceSHA256=sha(controls),referenceSHA256=sha(reference),origin=origin,reference=ref,arms=results)
                (out/'comparison.json').write_text(json.dumps(report,indent=2))
            pg.evaluate('id=>rec.releaseTrainingView(id)',snap)
            valid=[x for x in results if x.get('passed')]
            if not valid:return
            win=max(valid,key=lambda x:x['gainM']);p=out/f"{win['mph']}-prefix.jsonl";tape=read_prefix(p)
            # A partial training benefit must survive all the way to Nike before it can
            # replace a complete demonstration. Continue in the traffic created by this arm.
            pg.evaluate('s=>rec.resetTrial({seed:s,station:0})',seed)
            common=apply(pg,tape)
            if common['frame']!=check*60 or abs(common['remainingM']-win['remainingM'])>1e-6:raise ValueError('Changed selected traffic')
            pg.evaluate("async s=>{window.beam=await rec.createDemonstrationSearch(s,true)}",seed)
            while True:
                x=pg.evaluate('beam.advance()')
                if x['done'] or x['seconds']>=card['actualEnd'][0]/60:break
            final=tape+pg.evaluate('beam.result()')['controls']
            if any(fr!=i*12 for i,(fr,c) in enumerate(final)):raise ValueError('Interrupted drive')
            (out/f'{seed}-controls.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in final))
            (out/'finish.json').write_text(json.dumps(dict(seed=seed,source=sha(reference),prefix=sha(p),focused=win,search=x,originalSeconds=card['actualEnd'][0]/60),indent=2))
            print(x,flush=True)
        finally:b.close()

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('source','verified','out'):a.add_argument(k,type=Path)
    for k in ('seed','start','check'):a.add_argument('--'+k,type=int,required=True)
    a.add_argument('--url',required=True);run(**vars(a.parse_args()))
