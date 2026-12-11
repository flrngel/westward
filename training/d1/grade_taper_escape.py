"""Check whether the native driver can clear a photographed ending lane without intervention."""
import argparse,json
from pathlib import Path
from grade_short_pass_drives import identity
from compare_commute import receipt

def run(reference,candidate,checkpoint,out,seed):
    a,b=map(receipt,(reference,candidate));rev=identity(checkpoint)
    if seed==61583 or a['decisionInputSchema']!='road' or b['decisionInputSchema']!='road-taper-return':raise ValueError('Independent matched taper study required')
    for r in (a,b):
        if r['seed']!=seed or r['routeIndex']!=2 or r['trafficDensity']!='moderate' or r['startFrame'] or r.get('branchedFrom') or r.get('initialAlternative') or r['policyRevision']!=rev or r['controlHz']!=5 or r['instrumentHz']!=60:raise ValueError('Unexpected driving settings')
    if a['cameraRuntime']!=b['cameraRuntime']:raise ValueError('Different camera builds')
    first=None;gains=[];bad=False;choices=0;offers=0
    with reference.with_suffix('.jsonl').open() as aa,candidate.with_suffix('.jsonl').open() as bb:
        for i,(left,right) in enumerate(zip(aa,bb)):
            x,y=map(json.loads,(left,right));f=i*12
            if x['observationFrame']!=f or y['observationFrame']!=f:raise ValueError('Unmatched clocks')
            for q in (x,y):
                d=q['decisionInterval'];k=q['operator'];menu=q['modelInput']['feasiblePaths']
                if d['authority']=='experiment' or (d['authority']=='guard' and list(menu)!=['yield']) or any(k['actualCommand'][v]!=p for v,p in q['command'].items()):raise ValueError('External controller or changed actuator')
                bad|=bool(k['disabled'] or k['contacts']['contacts'] or k['contacts']['peopleHit'] or k['collisions'] or k['motion']!='road' or any(e['aspect']=='red' for e in k.get('signalCrossings',[])))
            added=[p for p in y['modelInput']['feasiblePaths'] if p not in x['modelInput']['feasiblePaths'] and p in ('change_left','change_right')]
            if first is None:
                if x['inputSHA256']!=y['inputSHA256'] or x['samples']!=y['samples']:raise ValueError('Physical prefix diverged before a new lane proposal at '+str(f))
                if added:first=dict(frame=f,newOffers=added,selected=y['decisionInterval']['maneuver'])
                elif x['command']!=y['command']:raise ValueError('Different controls before the optional lane return at '+str(f))
            choices+=int(y['decisionInterval']['modelCalled']);offers+=int(bool(added))
            if k['frame'] in (150*60,210*60):gains.append(x['operator']['remainingM']-y['operator']['remainingM'])
            if k['frame']>=210*60:break
    good=first is not None and not bad and len(gains)==2 and min(gains)>=20 and choices>0
    report=dict(seed=seed,passed=good,firstOffer=first,pairedClockGainM=gains,incident=bad,modelCalls=choices,differentReturnMenus=offers)
    out.write_text(json.dumps(report,indent=2));print(report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ('reference','candidate','checkpoint','out'):p.add_argument(a,type=Path)
    p.add_argument('--seed',type=int,required=True);run(**vars(p.parse_args()))
