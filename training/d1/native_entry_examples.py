"""Recover D1's actual two-minute pass/continue comparisons, using recorded sensor data for every input."""
import copy,json
from pathlib import Path
from zipfile import ZipFile
from build import view
from demonstration_seeds import splits
from grade_short_pass_drives import identity
from drivers.local_vision.passing_horizon import describe
from drivers.local_vision.sensor_harness import RouteEstimate

def measured(source,fork,nav,parent,photos):
    rr=json.loads(source.with_suffix('.result.json').read_text());sr=json.loads((fork/'stay.result.json').read_text());seed=rr['seed'];fr=sr['startFrame']
    if seed not in splits(True)['train'] or rr['startFrame'] or rr.get('branchedFrom') or rr.get('initialAlternative') or not sr['exactCounterfactual'] or rr['policyRevision']!=identity(parent) or any(rr[k]!=sr[k] for k in ('seed','routeIndex','controlHz','instrumentHz','trafficDensity','cameraRuntime','decisionInputSchema','policyRevision')):raise ValueError('Different native source drivers or environments')
    if rr['trafficDensity']!='moderate' or rr['routeIndex']!=2 or rr['controlHz']!=5 or rr['instrumentHz']!=60:raise ValueError('Unexpected native road')
    starts=[];arms={};origin=None
    for n,file in enumerate((source.with_suffix('.jsonl'),fork/'stay.jsonl')):
        values=[];calls=0;first=None
        for l in file.open():
            q=json.loads(l);f=q['observationFrame'];op=q['operator'];d=q['decisionInterval']
            if n==0 and f==fr-12:origin=op['remainingM']
            if f<fr:continue
            if f>=fr+7200:break
            if f!=fr+12*len(values) or op['frame']!=f+12 or op['trafficSeed']!=seed or op['disabled'] or op['motion']!='road' or op['collisions'] or op['contacts']['contacts'] or op['contacts']['peopleHit'] or any(e['aspect']=='red' for e in op.get('signalCrossings',[])):raise ValueError('Unsafe or discontinuous native action target')
            if f==fr:
                first=q;choice=d['maneuver'];seq=d['sequence']
                if n and choice!=sr['initialAlternative']:raise ValueError('Wrong fork action')
                if not n and not d['modelCalled']:raise ValueError('Parent did not make this choice')
                starts.append((q['inputSHA256'],q['modelViewSHA256'],q['modelInput'],q['modelQuery'],q['samples']))
            if (d['authority']=='experiment')!=(n==1 and d['sequence']==seq):raise ValueError('Unexpected intervention')
            if d['authority']=='guard' and list(q['modelInput']['feasiblePaths'])!=['yield']:raise ValueError('Discretionary guard')
            if any(op['actualCommand'][k]!=v for k,v in q['command'].items()):raise ValueError('Unapplied command')
            calls+=int(d['modelCalled']);values.append(op['remainingM'])
        if len(values)!=600 or not calls or origin is None or not first:raise ValueError('Incomplete two-minute evidence')
        if n==0:ref=first
        if choice in arms:raise ValueError('Identical choices')
        arms[choice]=dict(valid=True,incident=False,mid=origin-values[299],end=origin-values[-1],elapsedS=120,modelCalls=calls)
    if starts[0]!=starts[1] or len(arms)!=2 or 'proceed' not in arms:raise ValueError('Unmatched native start')
    name=next(n for n in arms if n!='proceed')
    if name not in ('change_left','change_right'):raise ValueError('Not a native pass')
    with ZipFile(source.with_suffix('.inputs.zip')) as archive:png=view(ref,archive.read(f'{fr:07d}.jpg'))
    s=copy.deepcopy(ref['modelInput']);q=copy.deepcopy(ref['modelQuery']);plans={p['name']:p for p in ref['roadScene']['plans'] if p['allowed']}
    route=RouteEstimate(json.loads(nav.read_text()));route.station=ref['observation']['routeEstimate']['stationM']
    if describe(s,q,plans,route)<1 or 'passingLane' not in s['feasiblePaths'][name]:raise ValueError('Unobserved passing-lane description')
    photos.mkdir(parents=True,exist_ok=True);p=photos/f'{seed}-{fr}.png';p.write_bytes(png)
    win=arms[name];stay=arms['proceed'];diff=[win[k]-stay[k] for k in ('mid','end')]
    item=dict(seed=seed,section=-fr-1,frame=fr,state=s,query=q,menu=list(s['feasiblePaths']),image='native/'+p.name,pixels=ref['modelViewSHA256'])
    return dict(input=item,target=dict(arms={name:dict(shift=win,keep=stay,delta=diff[1],earlierSignedM=diff[0])})),dict(seed=seed,frame=fr,passChoice=name,relativeProgressM=diff,sourceModelCalls=[stay['modelCalls'],win['modelCalls']],passingLane=s['feasiblePaths'][name]['passingLane'])
