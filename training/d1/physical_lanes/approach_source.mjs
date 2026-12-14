// Detached placement only. Neither the native D1 runner nor the road planner can invoke it.
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {vehicleSample} from '../../../src/vehicle-sensors.js';
import {recorder} from './snapshot.mjs';
import {road,trial} from './teacher_control.mjs';

export function placement(sim,trip,net,seed,waitForGap){
  if(seed===61583||sim.initialSeed!==seed||sim.frame!==0)throw Error('Invalid approach source');
  const mods={referenceGeometry,routeSignalCrossings,vehicleProfiles};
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

  if(at)snaps.restore(snap);
  return {end,bar,stop,at,source,tape:at?{controls:tape.filter(([f])=>f<at.frame),history,initial:[origin.s,0],at}:null};
}
