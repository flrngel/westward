import {createReadStream,readFileSync,writeFileSync} from 'node:fs';
import {createInterface} from 'node:readline';
import {gunzipSync} from 'node:zlib';
import {Network} from '../../src/network.js';
import {WalkingNetwork} from '../../src/walking.js';
import {Simulation} from '../../src/simulation.js';
import {terrainElevation} from '../../src/terrain-profile.js';
import {createRoadHeights} from '../../src/city-roads.js';
import {startModelRoute} from '../../scripts/nike-commute/route-start.js';
import {vehicleSample} from '../../src/vehicle-sensors.js';
import {onboardItinerary} from '../../src/onboard-itinerary.js';
import {vehicleFootprint} from '../../src/vehicle-contact.js';
import {road} from './physical_lanes/teacher_control.mjs';
const [source,frameArg,observations,output]=process.argv.slice(2),frame=Number(frameArg),seed=152009;
const rows=JSON.parse(readFileSync(observations)),data=k=>JSON.parse(gunzipSync(readFileSync(new URL('../../public/data/'+k+'.json.gz',import.meta.url))));
const d=data('portland'),net=new Network(d),walk=new WalkingNetwork(d,data('crossings'),net),el=terrainElevation(d.terrain);
const sim=new Simulation(d,{elevation:el,roadElevation:createRoadHeights(d.roads,el)},net,walk,{ephemeral:true});sim.density='moderate';
const trip=startModelRoute(sim,seed,0);sim.lockstep=true;sim.setMode('agent');
const rr=road(onboardItinerary(trip.route,trip.start,net),trip.start),result=[],before={lateral:0,speed:0};let bus=[vehicleSample(sim.ego,before,0)],tick=0;
for await(const l of createInterface({input:createReadStream(source),crlfDelay:Infinity})){
 const q=JSON.parse(l),f=q.observationFrame,e=sim.ego,op=q.operator;
 if(f!==sim.frame||op.trafficSeed!==seed||q.samples.length!==bus.length)throw Error('Wrong source');
 for(const [i,s] of bus.entries())for(const [k,v] of Object.entries(s))if(typeof v==='number'?Math.abs(q.samples[i][k]-v)>1e-5:q.samples[i][k]!==v)throw Error('Different wheel or inertial history');
 if(f===frame){
  const ref=rr.project(e.x,e.z,rr.index(q.observation.routeEstimate.stationM)),sn=Math.sin(e.yaw),cs=Math.cos(e.yaw);
  for(const [id,separated,at,center] of rows){
   const matches=sim.actors.filter(a=>Math.abs(a.y-e.y)<4&&['car','bus','truck','van'].includes(a.kind)).map(a=>{const dx=a.x-e.x,dz=a.z-e.z;return [Math.hypot(dz*sn-dx*cs-center[0],dx*sn+dz*cs-center[1]),a]}).sort((x,y)=>x[0]-y[0]);
   if(matches[0][0]>2.8||matches[1][0]<matches[0][0]+.9)throw Error('Camera body does not identify a distinct physical vehicle');
   const a=matches[0][1],tr=rr.project(a.x,a.z,ref.ix,-35,45),ang=a.yaw-tr.yaw,shape=vehicleFootprint(a.kind),radius=(Math.abs(Math.cos(ang))*shape.width+Math.abs(Math.sin(ang))*shape.length)/2;
   result.push({id,separated,physicalId:a.id,bodyErrorM:matches[0][0],receiverSideM:tr.side,radiusM:radius,verifiedUntil:f,physicallyOutside:Math.abs(tr.side)-radius>1.6});
  }
 }
 if(f>=frame&&f<=frame+132){
  const own=rr.project(e.x,e.z,rr.index(q.observation.routeEstimate.stationM));
  for(const r of result){const a=sim.actors.find(b=>b.id===r.physicalId),tr=rr.project(a.x,a.z,own.ix,-36,45),ang=a.yaw-tr.yaw,s=vehicleFootprint(a.kind);
   const half=(Math.abs(Math.cos(ang))*s.width+Math.abs(Math.sin(ang))*s.length)/2;r.physicallyOutside&&=Math.abs(tr.side)-half>1.6;r.verifiedUntil=f;}
 }
 if(f>=frame+132)break;
 sim.command(q.command);bus=[];while(sim.frame<op.frame){sim.step(1/60);bus.push(vehicleSample(e,before,1/60))}
 if(Math.abs(e.odometer-op.odometerM)>1e-5||e.collisions!==op.collisions||sim.safety.current.counts.contacts!==op.contacts.contacts)throw Error('Different physical trajectory');
 tick++;
}
if(result.length!==rows.length||result.some(r=>r.verifiedUntil!==frame+132))throw Error('Missing physical horizons');
const passed=result.some(r=>r.separated&&r.physicallyOutside)&&result.some(r=>!r.separated&&!r.physicallyOutside)&&result.every(r=>!r.separated||r.physicallyOutside);
writeFileSync(output,JSON.stringify({passed,ticks:tick,frame,result},null,2));console.log(passed,result);
