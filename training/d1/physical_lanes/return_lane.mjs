// Detached labels for early and late returns from an actually occupied parallel lane.
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {recorder} from './snapshot.mjs';
import {road,trial} from './teacher_control.mjs';
import registry from './demonstration_seeds.json' with {type:'json'};

import {acceptedSeeds as sampled} from './opportunity_scout.mjs';

export function compareReturn(sim,trip,net,{seed,frame,station,side,upstreamBar=null,terminalController=false}){
  if(seed===61583||!(Object.values(registry).flat().includes(seed)||sampled.includes(seed))||sim.initialSeed!==seed||
     sim.frame!==frame||![-1,1].includes(side)||sim.ego.collisions||sim.safety.current.counts.contacts||
     sim.disabled||sim.ego.motion!=='road')throw Error('Invalid return-lane origin');
  const rr=road(onboardItinerary(trip.route,trip.start,net),trip.start);
  const project=s=>rr.project(sim.ego.x,sim.ego.z,rr.index(s),-40,60);
  const origin=project(station), span=rr.span(origin.s,side),offset=side*span[2];
  if(span[1]-origin.s<7||Math.abs(origin.side-offset)>.8)
    return {excluded:'Camera-inferred parallel lane differs from the physical lane'};
  const op=recorder(sim),snap=op.snap();
  const digest=()=>JSON.stringify([sim.frame,sim.seed,sim.ego.x,sim.ego.z,sim.ego.yaw,sim.ego.speed,sim.ego.odometer,
    sim.safety.current.counts,sim.actors.map(a=>[a.id,a.x,a.z,a.yaw,a.speed,a.cruise])]);
  const original=digest(),mod={vehicleProfiles,referenceGeometry,routeSignalCrossings};
  function arm(dest,pace=null){
    const events=[],audit=pace===null?null:routeSignalCrossings(sim);let minStopRoom=Infinity,settledAtS=null,frontAtSettleM=null;
    let prev=origin.s,mid=null,lat3=null,earlySettled=false,unsafeRear=false;const step=sim.step,own=Object.hasOwn(sim,'step');
    try{
      sim.step=function(dt){
        const val=step.call(sim,dt);if(audit)audit(events);if((sim.frame-frame)%12===0){
          const p=project(prev);prev=p.s;
          if(sim.frame-frame===180)lat3=p.side;
          if(sim.frame-frame===3600)mid=prev-origin.s;
          if(dest===0&&!earlySettled){
            if(pace!==null){const v=sim.ego.speed;minStopRoom=Math.min(minStopRoom,upstreamBar-(p.s-origin.s)-2.33-1.-.45*v-v*v/(2*3.4));}
            // Check the receiver's response room while actually entering its lane.
            for(const car of sim.actors){
              if(Math.abs(car.y-sim.ego.y)>3.3||Math.hypot(car.x-sim.ego.x,car.z-sim.ego.z)>45)continue;
              const b=rr.project(car.x,car.z,p.ix,-36,75),a=b.yaw-car.yaw,f=vehicleProfiles[car.kind]??{length:1.9,width:.7};
              const lx=.5*(Math.abs(Math.cos(a))*f.width+Math.abs(Math.sin(a))*f.length);
              const lz=.5*(Math.abs(Math.sin(a))*f.width+Math.abs(Math.cos(a))*f.length);
              if(Math.abs(b.side)>1.05+lx||b.s>=p.s)continue;
              const pace=Math.max(0,(car.speed||0)*Math.cos(a)),rear=p.s-b.s-lz-2.33;
              if(rear<2.7+.5*pace+Math.max(0,(pace**2-sim.ego.speed**2)/7.6))unsafeRear=true;
            }
            earlySettled=Math.abs(p.side)<.6;
            if(earlySettled){settledAtS=(sim.frame-frame)/60;frontAtSettleM=p.s-origin.s+2.33;}
          }
        }return val;
      };
      const limit=pace===null?null:(st,v)=>{
        if(earlySettled)return Infinity;
        const room=Math.max(0,upstreamBar-(st-origin.s)-2.33-1.-.2*Math.max(v,0));
        const margin=3.4*(.45+.1);
        return Math.min(pace,Math.max(0,Math.sqrt(margin**2+2*3.4*room)-margin));
      };
      if(terminalController&&limit){
        limit.nativeReach=delta=>Math.max(7.+pace,4.*Math.abs(delta),pace*Math.sqrt(6*Math.abs(delta)/2.1));
        limit.acceleration=(st,v,center)=>{
          if(earlySettled)return Infinity;
          const yaw=sim.ego.yaw-center.yaw;
          const nose=Math.abs(Math.cos(yaw))*2.33+Math.abs(Math.sin(yaw))*.99;
          const room=upstreamBar-(st-origin.s)-nose-1.-.1*Math.max(v,0);
          const margin=3.4*(.45+.1);
          const next=Math.max(0,Math.sqrt(Math.max(0,margin**2+2*3.4*room))-margin);
          return (next-v)/.2;
        };
      }
      const end=trial(sim,rr,origin.s,dest,mod,120,0,true,null,0,Infinity,0,limit);
      const incident=end.invalid||end.collisions||end.contacts||end.red||end.off||end.disabled;
      const ok=Boolean((pace===null||minStopRoom>=0)&&!incident&&!unsafeRear&&(end.frames===7200||sim.arrived)&&(dest!==0||earlySettled));
      return {ok,...(pace===null?{}:{pace,settledAtS,frontAtSettleM,minStopRoom,crossings:events}),mid:mid??(sim.arrived?prev-origin.s:null),endM:prev-origin.s,arrived:sim.arrived,elapsedS:(sim.frame-frame)/60,lat3,unsafeRear,end};
    }finally{
      if(own)sim.step=step;else delete sim.step;
      op.restore(snap);if(digest()!==original)throw Error('Return fork changed its original traffic');
    }
  }
  if(upstreamBar!==null){
    if(!Number.isFinite(upstreamBar)||upstreamBar<=0)throw Error('Invalid camera bar');
    const results={};for(const pace of [1.25,2.2,3.4])results[pace]=arm(0,pace);
    for(const pace of [3.4,2.2,1.25])if(JSON.stringify(results[pace])!==JSON.stringify(arm(0,pace)))throw Error('Merge pace depends on test order');
    return {seed,frame,side,start:origin.s,upstreamBar,results,repeated:true};
  }
  const arms={stay:arm(side),shift:arm(0)};
  if(JSON.stringify(arm(0))!==JSON.stringify(arms.shift)||JSON.stringify(arm(side))!==JSON.stringify(arms.stay))
    throw Error('Return fork depends on trial order');
  return {seed,frame,side,start:origin.s,arms,repeated:true};
}
