"""Compare the native pedal response with a same-origin, possibly longer control tape."""
import argparse,json
from pathlib import Path

def grade(reference,candidate,arc=False,pace=False,combined=False,release=False):
    receipts=[json.loads(p.with_suffix('.result.json').read_text())for p in (reference,candidate)]
    a,b=receipts
    for field in ('seed','trafficDensity','routeStartM','routeIndex','controlHz','instrumentHz','decisionInputSchema','cameraRuntime'):
        if a[field]!=b[field]:raise ValueError('Different physical trial setting: '+field)
    if a['policyRevision']==b['policyRevision'] or a['seed']==61583 or a['controlTicks']<b['controlTicks'] or any(r['startFrame']or r['branchedFrom']for r in receipts):
        raise ValueError('Not an independent native comparison')
    first=None;total=0;original=trained=0;changed=[];clean=[True,True];gains={}
    with reference.open()as f,candidate.open()as h:
        for i,line in enumerate(h):
            fr=i*12;u,v=json.loads(next(f)),json.loads(line)
            for j,q in enumerate((u,v)):
                d=q['decisionInterval'];op=q['operator'];c=op['contacts']
                if q['observationFrame']!=fr or op['frame']!=fr+12:raise ValueError('Skipped control')
                if any(op['actualCommand'][k]!=x for k,x in q['command'].items()):raise ValueError('Intervention')
                clean[j]&=d['authority']in ('model','guard') and op['motion']=='road' and not(op['disabled']or op['collisions']or c['contacts']or c['peopleHit']or any(t['aspect']=='red' for t in op.get('signalCrossings',[])))
            d=v['decisionInterval'];plan=v['roadScene']['plans'][1];proof=plan.get('releaseEvidence' if release else 'paceEvidence' if pace else 'corridorEvidence')
            if release and proof and not (v['observation']['vehicle']['wheelSpeedMps'] <= plan['targetMps'] < proof['originalTargetMps']):
                raise ValueError('Unexpected release target')
            if arc:
                projected=[a for a in v['roadScene']['actors'] if a.get('forecastSource')=='measured approach along bend']
                proof=dict(actors=[a['id']for a in projected]) if projected else None
            if proof and (arc or d['maneuver']=='proceed'):
                if arc:
                    total+=1
                    if len(changed)<8:changed.append(dict(frame=fr,**proof,maneuver=d['maneuver']))
                else:
                    if d['authority']!='model' or not plan['allowed'] or plan['conflict']:raise ValueError("Motion without D1")
                    total+=1
                    if len(changed)<8:changed.append(dict(frame=fr,**proof,target=plan['targetMps']))
            if first is None:
                if u['inputSHA256']!=v['inputSHA256'] or u['samples']!=v['samples']:raise ValueError('Source diverged before the first action')
                if u['command']!=v['command']:
                    before=u['decisionInterval']
                    vote=bool(combined and before["modelCalled"] and d["modelCalled"]
                              and any(x in u["onboardPassGeometry"] and y in ("proceed","slow_for_traffic","follow")
                                      for x,y in ((before["maneuver"],d["maneuver"]),(d["maneuver"],before["maneuver"])))
                              and all(u[k]==v[k] for k in ("modelInput","modelViewSHA256","onboardPassGeometry","modelQuery")))
                    if not (proof or vote):raise ValueError('First different command had no evidence')
                    first=dict(frame=fr,sha=v['inputSHA256'],original=u['decisionInterval']['maneuver'],trained=d['maneuver'],before=u['command'],after=v['command'])
                    if combined:first['passChoice']=vote
            original=u['operator']['remainingM'];trained=v['operator']['remainingM']
            if (i+1)%25==0:gains[(i+1)//5]=round(original-trained,3)
    if i+1!=b['controlTicks']:raise ValueError('Incomplete comparison')
    return dict(seed=b['seed'],seconds=(i+1)/5,first=first,examples=changed,uses=total,clean=clean,gains=gains,gainM=round(original-trained,3))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('reference','candidate','out'):p.add_argument(k,type=Path)
    p.add_argument('--release',action='store_true');p.add_argument('--pace',action='store_true');p.add_argument('--arc',action='store_true');t=p.parse_args();q=grade(t.reference,t.candidate,t.arc,t.pace,release=t.release);t.out.write_text(json.dumps(q,indent=2));print(q)
