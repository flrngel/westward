"""Measure the rest of each qualified training approach when a local lead fails to predict arrival."""
import argparse,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from compare_queue_arrivals import read_prefix,apply
from demonstration_seeds import splits
from teacher_queue_returns import sha

def run(approaches,original,verified,out,url):
    report=json.loads((approaches/'comparison.json').read_text());seed=report['seed']
    if seed not in splits(True)['train']:raise ValueError('Training roads only')
    source=original/f'{seed}-controls.jsonl';base=verified/f'{seed}-source.jsonl'
    card=json.loads((verified/f'{seed}-browser-receipt.json').read_text())
    if not card['reachedGoal'] or card['incident'] or card['sourceTapeSHA256']!=sha(base) or sha(base)!=report['referenceSHA256'] or sha(source)!=report['sourceSHA256']:raise ValueError('Invalid source')
    first=json.loads((approaches/'finish.json').read_text());start=report['start']*5;anchor=read_prefix(source)[:start];out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel='chrome',args=['--use-angle=metal'])
        try:
            pg=b.new_page(viewport={'width':1600,'height':900})
            pg.route('**/finish-arrivals',lambda r:r.fulfill(content_type='text/html',body='<canvas></canvas>'))
            pg.goto(url.rstrip('/')+'/finish-arrivals')
            pg.evaluate("""async seed=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station:0});}""",seed)
            for arm in sorted(report['arms'],key=lambda a:-a.get('gainM',0)):
                if not arm.get('passed') or arm['mph']==first['focused']['mph']:continue
                d=out/str(arm['mph']);d.mkdir(exist_ok=True);path=approaches/f"{arm['mph']}-prefix.jsonl";cc=read_prefix(path)
                if len(cc)!=report['check']*5 or cc[:start]!=anchor:raise ValueError('Changed upstream traffic')
                pg.evaluate('s=>rec.resetTrial({seed:s,station:0})',seed)
                w=apply(pg,cc)
                if w['frame']!=report['reference']['frame'] or abs(w['remainingM']-arm['remainingM'])>1e-6:raise ValueError('Could not reproduce the independent gate')
                pg.evaluate("async s=>{window.search=await rec.createDemonstrationSearch(s,true)}",seed)
                while True:
                    x=pg.evaluate('search.advance()')
                    if x['done'] or x['seconds']>=card['actualEnd'][0]/60:break
                tape=cc+pg.evaluate('search.result()')['controls']
                if any(fr!=i*12 for i,(fr,c) in enumerate(tape)):raise ValueError('Incomplete approach')
                (d/f'{seed}-controls.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in tape))
                z=dict(seed=seed,source=sha(base),prefix=sha(path),focused=arm,search=x,originalSeconds=card['actualEnd'][0]/60)
                (d/'comparison.json').write_text(json.dumps(z,indent=2));print(arm['mph'],x,flush=True)
        finally:b.close()

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('approaches','original','verified','out'):a.add_argument(name,type=Path)
    a.add_argument('--url',required=True);run(**vars(a.parse_args()))
