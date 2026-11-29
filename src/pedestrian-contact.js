import {clamp} from './road-utils.js';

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
  const h=a.injury,age=sim.elapsed-h.at;
  if(h.outcome==='stumble'){
    if(age>.95){a.injury=null;return;}
    a.speed=0;return;
  }
  a.speed=0;
  const travel=h.slide*(1-Math.exp(-4*dt))/4;
  a.x+=Math.sin(h.heading)*travel;a.z+=Math.cos(h.heading)*travel;h.slide*=Math.exp(-4*dt);
  a.y=a.walk?.road?sim.city.roadElevation(a.walk.road,a.x,a.z)+.04:sim.city.elevation(a.x,a.z)+.04;
}

export function pedestrianContacts(sim,dt){
  for(const p of sim.actors){
    if(p.kind!=='pedestrian'||!p.before)continue;
    const contacts=p.contacts??=new Set(),near=new Set();
    for(const car of sim.neighbors(p.x,p.z)){
      const shape=vehicleProfiles[car.kind??'ego'];if(!shape||!car.before)continue;
      if(car===sim.ego&&sim.splash)continue;
      const w=shape.width/2,l=shape.length/2;
      if(Math.abs(car.x-p.x)>l+2||Math.abs(car.z-p.z)>l+2)continue;
      const [x,z]=localPoint(car.before,p.before),[ex,ez]=localPoint(car,p);
      const dx=ex-x,dz=ez-z,down=p.injury&&p.injury.outcome!=='stumble';
      const radius=down?.52:.29,height=down?.45:1.75;
      const key=car.id||'ego';
      const time=sweep(x,z,dx,dz,w,l,radius);
      const vertical=(car.before.y-p.before.y)+(car.y-car.before.y-p.y+p.before.y)*(Number.isFinite(time)?time:1);
      if(vertical>height||vertical< -1.45)continue;
      const distance=Math.hypot(Math.max(0,Math.abs(ex)-w),Math.max(0,Math.abs(ez)-l));
      if(distance<radius+.20)near.add(key);
      if(!Number.isFinite(time)||contacts.has(key))continue;
      const vx=(car.x-car.before.x)/dt,vz=(car.z-car.before.z)/dt,vehicleSpeed=Math.hypot(vx,vz);
      if(vehicleSpeed<.12)continue;
      const hx=x+dx*time,hz=z+dz*time,nx=hx-clamp(hx,-w,w),nz=hz-clamp(hz,-l,l);
      const normal=Math.hypot(nx,nz),relative=Math.hypot(dx,dz)/dt;
      const closing=normal?Math.max(0,-(dx*nx+dz*nz)/(normal*dt)):relative;
      // Synthetic scenario outcomes, not injury probabilities.
      const previous=p.injury?.outcome;
      const load=.8*closing+.2*relative;
      const fatal=previous==='fatal'||load>=12;
      const outcome=fatal?'fatal':down||load>=1.45?'fallen':'stumble';
      const heading=Math.atan2(vx,vz);
      const newKnockdown=Boolean(!down&&outcome!=='stumble'),newFatality=fatal&&previous!=='fatal';
      if(!down)p.injury={outcome,at:sim.elapsed,heading,slide:Math.min(4,load*.29)};
      else if(newFatality)p.injury.outcome=outcome;
      p.speed=0;p.waiting=false;
      if(outcome!=='stumble')p.yaw=p.injury.heading;
      contacts.add(key);
      sim.safety.record(sim,car,p,{outcome,newKnockdown,newFatality,impactSpeedMps:vehicleSpeed,relativeSpeedMps:relative,
        gear:car===sim.ego?car.gear:'D',
        ...(car===sim.ego?{driver:sim.mode,steeringWheelDeg:car.wheelDeg,throttle:car.throttle,brake:car.brake}:{})});
      if(car===sim.ego){car.collisions++;car.speed*=.96;}
    }
    for(const k of contacts)if(!near.has(k))contacts.delete(k);
  }
}
