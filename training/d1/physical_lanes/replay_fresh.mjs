// Detached counterfactual labels for the fresh camera collector. This module is never imported by the driver.
import {readFileSync,writeFileSync,readdirSync,existsSync,renameSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {Network} from '../../../src/network.js';
import {WalkingNetwork} from '../../../src/walking.js';
import {Simulation} from '../../../src/simulation.js';
import {terrainElevation} from '../../../src/terrain-profile.js';
import {createRoadHeights} from '../../../src/city-roads.js';
import {startModelRoute} from '../../../scripts/nike-commute/route-start.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {vehicleSample} from '../../../src/vehicle-sensors.js';
import {recorder} from './snapshot.mjs';
import {road} from './reference_follower.mjs';
import {continuation} from './continuation.mjs';
import {decisionTrial} from './decision_trial.mjs';
const continuing=process.argv.includes('--continuations');
const root=resolve(process.argv[2]),json=f=>JSON.parse(readFileSync(f)),records=f=>readFileSync(f,'utf8').trim().split('\n').filter(Boolean).map(JSON.parse);
const data=f=>JSON.parse(gunzipSync(readFileSync('public/data/'+f+'.json.gz')));
const d=data('portland'),n=new Network(d),walk=new WalkingNetwork(d,data('crossings'),n);
const elev=terrainElevation(d.terrain),height=createRoadHeights(d.roads,elev);
for(const dir of readdirSync(root).sort()){
 const folder=join(root,dir),rfile=join(folder,'receipt.json'),ofile=join(folder,continuing?'continued.jsonl':'paired.jsonl');
 if(!existsSync(rfile))continue;
 if(existsSync(ofile) && records(ofile).every(row=>continuing ? row.follow : row[4] && row[6] && row[11]))continue;
 const r=json(rfile);
 if(![11003,13901,18211,22307,26513,30703,35419,39047].includes(r.seed)||r.density!=='moderate'||r.source!=='camera exploration policy')throw Error('Unexpected source');
 // Road edges share painted crossings. A fresh simulator has no previous
 // activeMarks set to clear, so another episode's pedestrians must be released here.
 for(const mark of walk.markings){mark.waiting=0;mark.occupied=0;}
 const s=new Simulation(d,{elevation:elev,roadElevation:height},n,walk,{ephemeral:true});s.density=r.density;
 const {start,route}=startModelRoute(s,r.seed,r.startM);s.lockstep=true;s.setMode('agent');
 const rr=road(onboardItinerary(route,start,n),start),fork=recorder(s),before={lateral:0,speed:0};
 const by=new Map(records(join(folder,'choices.jsonl')).map(j=>[j.frame,j])),geos=new Map(records(join(folder,'operator.jsonl')).map(j=>[j.frame,j.actors]));
 let bus=[vehicleSample(s.ego,before,0)],output=[];
 const fp=()=>JSON.stringify([s.frame,s.seed,s.ego.x,s.ego.z,s.ego.yaw,s.ego.speed,s.ego.odometer,s.safety.current.counts,s.actors.map(a=>[a.id,a.x,a.y,a.z,a.yaw,a.speed,a.cruise])]);
 for(const st of records(join(folder,'trace.jsonl'))){
    if(st.frame!==s.frame||JSON.stringify(st.samples)!==JSON.stringify(bus))throw Error('Instrument mismatch '+dir+'/'+st.frame);
    const j=by.get(s.frame);
    if(j){
       const ref=referenceGeometry(s,{trafficOnly:true}).actors,g=geos.get(s.frame);
       if(!g||g.length!==ref.length||ref.some((a,i)=>a.actorId!==g[i][0]||a.kind!==g[i][1]||Math.hypot(a.center[0]-g[i][2],a.center[1]-g[i][3])>1e-5||Math.abs(a.axisDeg-g[i][4])>1e-5))throw Error('Traffic mismatch '+dir+'/'+s.frame);
       const saved=fork.snap(),signature=fp();
       const row={frame:s.frame,pixels:j.pixels,exposureSHA256:j.exposureSHA256};
       if(continuing){
          row.follow=[];
          for(const go of [false,true]){
             row.follow.push(continuation(s,rr,j,go,{vehicleProfiles,referenceGeometry,routeSignalCrossings}));
             fork.restore(saved);if(fp()!==signature)throw Error('State changed across continuing branches');
          }
       }else for(const holdTicks of [4,6,11]){
          const result=[];
          for(const go of [false,true]){
             result.push(decisionTrial(s,rr,{...j,holdTicks},go,{vehicleProfiles,routeSignalCrossings}));
             fork.restore(saved);if(fp()!==signature)throw Error('State changed across the branch')
          }
          row[holdTicks]=result;
       }
       output.push(JSON.stringify(row));
    }
    bus=[];s.command(st.command);while(s.frame<st.endFrame&&!s.disabled&&!s.arrived){s.step(1/60);bus.push(vehicleSample(s.ego,before,1/60))}
    if(s.frame!==st.endFrame||Math.abs(s.ego.odometer-st.odometerM)>1e-5||Math.abs(s.ego.speed*2.23693629-st.speedMph)>1e-5)throw Error('Divergent control '+dir+'/'+st.frame);
 }
 if(output.length!==r.choices||s.frame!==r.frames)throw Error('Incomplete replay '+dir);
 writeFileSync(ofile+'.partial',output.join('\n')+(output.length?'\n':''));renameSync(ofile+'.partial',ofile);console.log(dir,r.frames,output.length);
}
