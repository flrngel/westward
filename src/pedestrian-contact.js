import {clamp} from './road-utils.js';

import {advanceFall,startFall} from './fall-physics.js';
import {vehicleProfiles} from './vehicle-contact.js';
export function rememberPose(actor){
  const p=actor.before??={};p.x=actor.x;p.y=actor.y;p.z=actor.z;p.yaw=actor.yaw;
}
function localPoint(car,p){
  const dx=p.x-car.x,dz=p.z-car.z,c=Math.cos(car.yaw),s=Math.sin(car.yaw);
  return [dx*c-dz*s,dx*s+dz*c];
}
function boxEntry(x,z,dx,dz,hx,hz){
  let lo=0,hi=1;
  for(const [p,v,half] of [[x,dx,hx],[z,dz,hz]]){
    if(Math.abs(v)<1e-8){if(Math.abs(p)>half)return Infinity;continue;}
    const a=(-half-p)/v,b=(half-p)/v;
    lo=Math.max(lo,Math.min(a,b));hi=Math.min(hi,Math.max(a,b));
    if(lo>hi)return Infinity;
  }
  return lo;
}
// Relative sweep of a pedestrian disc against the rotating vehicle footprint.
// The rounded corners prevent a diagonal near miss from becoming a label.
function sweep(x,z,dx,dz,w,l,r){
  let entry=Math.min(boxEntry(x,z,dx,dz,w+r,l),boxEntry(x,z,dx,dz,w,l+r));
  const v2=dx*dx+dz*dz;
  for(const cx of [-w,w])for(const cz of [-l,l]){
    const a=x-cx,b=z-cz,k=a*a+b*b-r*r;
    if(k<=0)return 0;
    const dot=a*dx+b*dz,disc=dot*dot-v2*k;
    if(v2<1e-12||disc<0)continue;
    const t=(-dot-Math.sqrt(disc))/v2;if(t>=0&&t<=1)entry=Math.min(entry,t);
  }
  return entry;
}
export function updateInjuredPedestrian(a,sim,dt){
  if(a.injury.body){advanceFall(a,sim,dt);return;}
  if(sim.elapsed-a.injury.at>.95)a.injury=null;
  a.speed=0;
}

const walkerDiscs=[[0,.29]], mountedDiscs=[[-.51,.31],[0,.32],[.51,.31]];
function contactSample(car,p,w,l,dt){
  const [sx,sz]=localPoint(car.before,p.before),[ex,ez]=localPoint(car,p);
  const startYaw=p.before.yaw-car.before.yaw,endYaw=p.yaw-car.yaw;
  let hit=null,near=false;
  const nodes=p.injury?.body?.nodes,discs=p.kind==='bike'?mountedDiscs:walkerDiscs;
  for(let i=0;i<(nodes||discs).length;i++){
    const node=nodes?.[i],[offset,radius]=node?[0,node.radius]:discs[i];
    const [x,z]=node?localPoint(car.before,node.previous):[sx+offset*Math.sin(startYaw),sz+offset*Math.cos(startYaw)];
    const [lastX,lastZ]=node?localPoint(car,node.p):[ex+offset*Math.sin(endYaw),ez+offset*Math.cos(endYaw)];
    const dx=lastX-x,dz=lastZ-z;
    const gap=Math.hypot(Math.max(0,Math.abs(lastX)-w),Math.max(0,Math.abs(lastZ)-l));
    if(gap<radius+.25)near=true;
    const time=sweep(x,z,dx,dz,w,l,radius);
    if(!Number.isFinite(time)||(hit&&time>=hit.time))continue;
    const oldY=node?node.previous.y:p.before.y,newY=node?node.p.y:p.y;
    const vertical=car.before.y-oldY+time*(car.y-car.before.y-newY+oldY);
    const top=car.kind==='bus'?2.95:car.kind==='van'?2.2:1.45;
    if(vertical>(node?radius:1.75)||vertical< -top-(node?radius:0))continue;
    const hx=x+dx*time,hz=z+dz*time;
    let nx=hx-clamp(hx,-w,w),nz=hz-clamp(hz,-l,l);
    if(!nx&&!nz){
      if(w-Math.abs(hx)<l-Math.abs(hz))nx=Math.sign(hx)||1;
      else nz=Math.sign(hz)||1;
    }
    const length=Math.hypot(nx,nz);nx/=length;nz/=length;
    const yaw=car.before.yaw+(Math.atan2(Math.sin(car.yaw-car.before.yaw),Math.cos(car.yaw-car.before.yaw)))*time;
    hit={time,side:hx,relative:Math.hypot(dx,dz)/dt,closing:Math.max(0,-(dx*nx+dz*nz)/dt),
      nx:nx*Math.cos(yaw)+nz*Math.sin(yaw),nz:nz*Math.cos(yaw)-nx*Math.sin(yaw)};
  }
  return {hit,near};
}
export function pedestrianContacts(sim,dt){
  for(const p of sim.actors){
    const cyclist=p.kind==='bike';
    if((!cyclist&&p.kind!=='pedestrian')||!p.before)continue;
    const contacts=p.contacts??=new Set(),stillNear=new Set();
    for(const car of sim.neighbors(p.x,p.z)){
      const shape=vehicleProfiles[car.kind??'ego'];if(!shape||!car.before)continue;
      if(car===sim.ego&&sim.splash)continue;
      const w=shape.width/2,l=shape.length/2;
      if(Math.abs(car.x-p.x)>l+2||Math.abs(car.z-p.z)>l+2)continue;
      const down=Boolean(p.injury?.body);
      const {hit,near}=contactSample(car,p,w,l,dt),key=car.id||'ego';
      if(near)stillNear.add(key);
      if(!hit||contacts.has(key))continue;
      const vehicleSpeed=Math.hypot(car.x-car.before.x,car.z-car.before.z)/dt;
      if((vehicleSpeed<.12&&(!cyclist||down))||hit.relative<.12)continue;
      // Preserve the simulator's synthetic severity labels and incident counters.
      const load=.8*hit.closing+.2*hit.relative;
      const previous=p.injury?.outcome,fatal=previous==='fatal'||load>=12;
      const outcome=fatal?'fatal':down||load>=1.45?'fallen':'stumble';
      const newKnockdown=!down&&outcome!=='stumble',newFatality=fatal&&previous!=='fatal';
      const dismounted=cyclist&&newKnockdown;
      if(!down){
        p.injury={at:sim.elapsed,outcome,...(newKnockdown?startFall(p,car,hit,dt):{})};
        if(newKnockdown||!cyclist)p.speed=0;
        p.waiting=false;
      }else{
        p.injury.outcome=outcome;p.injury.body.sleeping=false;p.injury.body.quiet=0;
      }
      contacts.add(key);stillNear.add(key);
      sim.safety.record(sim,car,p,{outcome,newKnockdown,newFatality,dismounted,impactSpeedMps:vehicleSpeed,
        relativeSpeedMps:hit.relative,normalSpeedMps:hit.closing,contactNormal:{x:hit.nx,z:hit.nz},
        gear:car===sim.ego?car.gear:'D',
        ...(car===sim.ego?{driver:sim.mode,steeringWheelDeg:car.wheelDeg,throttle:car.throttle,brake:car.brake}:{})});
      if(car===sim.ego){car.collisions++;car.speed*=.96;}
    }
    for(const key of contacts)if(!stillNear.has(key))contacts.delete(key);
  }
}
