// Source placements are physically driven with a request to stop upstream. Never used by the native driver.
import {existsSync,readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {gunzipSync,gzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {Network} from '../../../src/network.js';
import {WalkingNetwork} from '../../../src/walking.js';
import {Simulation} from '../../../src/simulation.js';
import {terrainElevation} from '../../../src/terrain-profile.js';
import {createRoadHeights} from '../../../src/city-roads.js';
import {startModelRoute} from '../../../scripts/nike-commute/route-start.js';
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {vehicleSample} from '../../../src/vehicle-sensors.js';
import {recorder} from './snapshot.mjs';
import {road,trial} from './teacher_control.mjs';
import {compareReturn} from './return_lane.mjs';

const [out,...args]=process.argv.slice(2);const waitForGap=args.includes("--observed-gap"),witness=args.includes("--witness"),seeds=args.filter(v=>!v.startsWith("--"));const allowed=[361003,361019,361037,361051,363017,363029,367043,367021];
const data=n=>JSON.parse(gunzipSync(readFileSync(new URL('../../../public/data/'+n+'.json.gz',import.meta.url))));
const d=data('portland'),net=new Network(d),walk=new WalkingNetwork(d,data('crossings'),net),el=terrainElevation(d.terrain),roadElevation=createRoadHeights(d.roads,el);
const mods={referenceGeometry,routeSignalCrossings,vehicleProfiles};mkdirSync(out,{recursive:true});
for(const seed of seeds.map(Number)){if(!allowed.includes(seed))throw Error('Unregistered training seed');
 for(const [site,start] of [['bridge',207],['ramp',10977]]){
  const p=out+'/'+seed+'-'+site;if(witness){if(!existsSync(p+'.json')||existsSync(p+'.witness.json')||!JSON.parse(readFileSync(p+'.json')).at)continue;}else if(existsSync(p+'.json'))continue;
  const sim=new Simulation(d,{elevation:el,roadElevation},net,walk,{ephemeral:true});sim.density='moderate';
  const trip=startModelRoute(sim,seed,start);sim.lockstep=true;sim.setMode('agent');
  const map=onboardItinerary(trip.route,trip.start,net);const rr=road(map,trip.start),e=sim.ego,origin=rr.project(e.x,e.z,0,-5,20),end=rr.span(origin.s+1,1)[1];
  const bar=map.lights.reduce((a,b)=>Math.abs(b-end)<Math.abs(a-end)?b:a,Infinity);
  if(!Number.isFinite(bar)||Math.abs(end-bar)>30||bar<85)throw Error('Unexpected approach '+JSON.stringify([site,start,bar,end]));
  const stop=bar-(18+seed%7),limit=(st,v)=>Math.min(7,Math.sqrt(3.8*Math.max(0,stop-st-.45*v)));
  limit.holdLane=true;
  const snaps=recorder(sim),normal=sim.step,had=Object.hasOwn(sim,'step'),tape=[],bus=[vehicleSample(e,{speed:0,lateral:0},0)],before={speed:0,lateral:0};
  let gapSince=null,snap=null,at=null,previous=origin.s,reason='no green stopped opening',history=[];
  const audit=routeSignalCrossings(sim);const crossings=[];
  sim.step=function(dt){
   const z=normal.call(sim,dt);audit(crossings);bus.push(vehicleSample(e,before,dt));
   if(sim.frame%12===0&&!at){
    const pos=rr.project(e.x,e.z,rr.index(previous),-12,45);previous=pos.s;
    history.push([sim.frame,e.odometer,sim.remaining(),bus.splice(0)]);
    if(sim.frame>240&&e.speed<.16&&bar-pos.s>=15&&bar-pos.s<=32&&Math.abs(pos.side-rr.span(pos.s,1)[2])<.8&&!sim.disabled&&!e.collisions&&!sim.safety.current.counts.contacts&&e.motion==='road'&&!crossings.some(q=>q.aspect==='red')){
     const signs=referenceGeometry(sim,{trafficOnly:true}).signals.filter(q=>q.onRoute&&Math.cos(q.facingDeg*Math.PI/180)>.72&&q.stopLine[1]>=12&&q.stopLine[1]<=34);
     let open=signs.length===1&&signs[0].aspect==='green';
     if(open&&waitForGap)for(const car of sim.actors){
       if(Math.abs(car.y-e.y)>3.3||Math.hypot(car.x-e.x,car.z-e.z)>65)continue;
       const a=rr.project(car.x,car.z,pos.ix,-50,70),ang=a.yaw-car.yaw,shape=vehicleProfiles[car.kind]??{width:.65,length:.65};
       const lat=.5*(Math.abs(Math.cos(ang))*shape.width+Math.abs(Math.sin(ang))*shape.length);
       if(Math.abs(a.side)>1.05+lat)continue;
       const ext=2.33+.5*(Math.abs(Math.cos(ang))*shape.length+Math.abs(Math.sin(ang))*shape.width),dv=Math.max(0,car.speed*Math.cos(ang)),long=a.s-pos.s;
       if(long<=0){const rear=-long-ext;
         if(rear<3.7+.5*dv+dv*dv/7.6||rear+9-4*dv<3.7+.5*dv+Math.max(0,(dv*dv-3.4**2)/7.6)){open=false;break;}
       }else if(long-ext<6.5+.6*Math.max(0,3.4-dv)){open=false;break;}
     }
     if(!open)gapSince=null;else if(gapSince===null)gapSince=sim.frame;
     if(open&&(!waitForGap||sim.frame-gapSince>=48)){snap=snaps.snap();at={station:pos.s,frame:sim.frame,side:1,seed,upstreamBar:bar-pos.s,terminalController:true};}
    }
   }
   return z;
  };
  let source;try{source=trial(sim,rr,origin.s,1,mods,125,0,true,tape,0,Infinity,0,limit);}finally{if(had)sim.step=normal;else delete sim.step;}
  let outcomes=null,sha=null;
  if(at){snaps.restore(snap);const bytes=gzipSync(JSON.stringify({controls:tape.filter(([f])=>f<at.frame),history,initial:[origin.s,0],at}));sha=createHash('sha256').update(bytes).digest('hex');
   if(witness){const old=JSON.parse(readFileSync(p+'.json'));if(old.sha!==sha||old.at.frame!==at.frame)throw Error('Changed independently collected physical placement');
    writeFileSync(p+'.witness.json',JSON.stringify({seed,site,frame:at.frame,source:sha,nearby:referenceGeometry(sim,{trafficOnly:true}).actors}));continue;}
   outcomes=compareReturn(sim,trip,net,at);writeFileSync(p+'.tape.gz',bytes);reason=outcomes.excluded??'physical trials';}
  else if(witness)throw Error('Lost the original placement');
  writeFileSync(p+'.json',JSON.stringify({seed,site,start,end,bar,stop,at,reason,source,sha,outcomes}));console.log(seed,site,reason,at?.frame,Object.values(outcomes?.results||{}).map(v=>[v.pace,v.ok,v.unsafeRear,v.end.red]),source.invalid??'');
 }
}
