// Small position-based bodies, allocated only when a person is knocked down.
// Coordinates and velocities stay in world space, independent of camera or render rate.
import {Vector3} from 'three';
import {vehicleProfiles} from './vehicle-contact.js';

const delta=new Vector3();
function body(actor,edge){
  return {points:{},nodes:[],links:[],edge,floor:actor.y,quiet:0,sleeping:false};
}
function particle(b,name,actor,x,y,z,radius,weight,velocity){
  const c=Math.cos(actor.yaw),s=Math.sin(actor.yaw);
  const p=new Vector3(actor.x+c*x+s*z,actor.y+y,actor.z-s*x+c*z);
  const n={p,v:velocity(y,x),previous:p.clone(),radius,weight,grounded:false};
  b.points[name]=n;b.nodes.push(n);return n;
}
function link(b,a,z,min=1,max=min){
  const from=b.points[a],to=b.points[z],length=from.p.distanceTo(to.p);
  b.links.push({from,to,min:length*min,max:length*max});
}
function brace(b,names){
  for(let i=0;i<names.length;i++)for(let j=0;j<i;j++)link(b,names[i],names[j]);
}
function makeHuman(actor,edge,velocity){
  const b=body(actor,edge),seated=actor.kind==='bike';
  const add=(name,x,y,z,r,w)=>particle(b,name,actor,x,y,z,r,w,velocity);
  add('head',0,seated?1.46:1.59,seated ? 0.105:.02,.134,.75);
  for(const [side,s] of [['L',-1],['R',1]]){
    add('hip'+side,s*.10,seated ? 0.90:.82,seated?-.18:0,.123,.65);
    add('shoulder'+side,s*.16,seated?1.245:1.35,seated ? 0.025:0,.105,.72);
    add('elbow'+side,s*(seated ? 0.18:.25),seated?1.08:1.065,seated ? 0.14:-s*.043,.064,1.5);
    add('wrist'+side,s*(seated ? 0.20:.26),seated ? 0.93:.86,seated ? 0.37:s*.055,.054,2);
    add('knee'+side,s*.12,seated ? 0.63+s*.094:.47,seated ? 0.115:.044,.079,1.1);
    add('ankle'+side,s*.12,seated ? 0.35+s*.12:.083,seated?-s*.07:-.014,.075,1.6);
    link(b,'shoulder'+side,'elbow'+side);link(b,'elbow'+side,'wrist'+side);
    link(b,'hip'+side,'knee'+side);link(b,'knee'+side,'ankle'+side);
    // Flexion limits; the two segments inside each range remain independent.
    link(b,'shoulder'+side,'wrist'+side,.40,1.01);
    link(b,'hip'+side,'ankle'+side,.44,seated?1.24:1.005);
  }
  brace(b,['hipL','hipR','shoulderL','shoulderR','head']);
  link(b,'kneeL','kneeR',.62,2.5);link(b,'ankleL','ankleR',.5,3.2);
  return b;
}
function makeBicycle(actor,edge,velocity){
  const b=body(actor,edge);
  const add=(name,x,y,z,r)=>particle(b,name,actor,x,y,z,r,1,velocity);
  for(const [wheel,z] of [['front',.51],['rear',-.51]]){
    add(wheel+'Hub',0,.333,z,.025);
    for(let i=0;i<8;i++){
      const angle=i*Math.PI/4;
      add(wheel+i,0,.333+.31*Math.cos(angle),z+.31*Math.sin(angle),.022);
    }
  }
  add('leftGrip',-.22,.91,.36,.025);add('rightGrip',.22,.91,.36,.025);
  add('saddle',0,.81,-.19,.065);
  const frame=['frontHub','rearHub','leftGrip','rightGrip','saddle'];
  brace(b,frame);
  // Fix tire samples to a non-coplanar frame so a wheel can land on its side.
  for(const n of Object.keys(b.points))if(!frame.includes(n))for(const f of frame)link(b,n,f);
  return b;
}

export function startFall(actor,car,hit,dt){
  const edge=actor.edge??car.edge;
  const vx=(actor.x-actor.before.x)/dt,vz=(actor.z-actor.before.z)/dt;
  const normalSpeed=Math.min(hit.closing,15);
  const direction=new Vector3(hit.nx,0,hit.nz);
  const sideways=new Vector3(Math.cos(actor.yaw),0,-Math.sin(actor.yaw));
  const side=Math.sign(direction.dot(sideways))||Math.sign(hit.side)||1;
  const velocity=(frame)=>(height,x)=>{
    const factor=frame ? 0.34+.35*(1-height):.38+.39*Math.max(0,1.6-height);
    const v=new Vector3(vx,0,vz).addScaledVector(direction,normalSpeed*factor);
    // Contact acts below the rider's centre, creating rotation as the upper body carries on.
    v.y=normalSpeed*(frame ? 0.09:.18)+normalSpeed*.11*side*x;
    if(frame)v.addScaledVector(sideways,side*(height-.32)*Math.max(.85,normalSpeed*.42));
    else v.addScaledVector(sideways,side*(height-.8)*.48);
    return v;
  };
  return {body:makeHuman(actor,edge,velocity(false)),
    bicycle:actor.kind==='bike'?makeBicycle(actor,edge,velocity(true)):null};
}

function constrain({from,to,min,max}){
  delta.subVectors(to.p,from.p);
  const span=delta.length(),limit=Math.max(min,Math.min(span,max));
  if(Math.abs(span-limit)<1e-5||span<1e-8)return;
  delta.multiplyScalar((span-limit)/(span*(from.weight+to.weight)));
  from.p.addScaledVector(delta,from.weight);to.p.addScaledVector(delta,-to.weight);
}
function motorCollider(car,center){
  const size=vehicleProfiles[car.kind??'ego'];
  if(!size||Math.abs(center.y-car.y)>5||Math.hypot(center.x-car.x,center.z-car.z)>size.length*.5+2.6)return null;
  return {car,w:size.width*.49,l:size.length*.49,c:Math.cos(car.yaw),s:Math.sin(car.yaw)};
}
function projectMotor(n,{car,w,l,c,s},probe=false){
  const p=n.p,dx=p.x-car.x,dz=p.z-car.z,x=dx*c-dz*s,z=dx*s+dz*c;
  const side=w+n.radius-Math.abs(x),end=l+n.radius-Math.abs(z);
  if(side<=0||end<=0||p.y<car.y-.10)return;
  const passenger=!car.kind||car.kind==='car';
  const top=passenger ? 0.73+.70*Math.max(0,1-Math.abs(z+.18)/(l*.94)):car.kind==='bus'?2.95:2.2;
  const up=car.y+top+n.radius-p.y;
  if(up<=.00001)return;
  if(probe)return true;
  if(up<Math.min(side,end)){p.y+=up;return;}
  if(side<end){const push=(Math.sign(x)||1)*side;p.x+=c*push;p.z-=s*push;}
  else{const push=(Math.sign(z)||1)*end;p.x+=s*push;p.z+=c*push;}
}
function stepBody(b,anchor,sim,dt){
  const center=b.points[anchor].p,motors=[];
  for(const car of sim.neighbors(center.x,center.z)){
    if(sim.splash&&car===sim.ego)continue;
    const collider=motorCollider(car,center);
    if(collider)motors.push(collider);
  }
  if(b.sleeping){
    // A sleeping particle still needs a current sweep origin for incident detection.
    for(const n of b.nodes)n.previous.copy(n.p);
    if(!motors.some(m=>Math.abs(m.car.speed)>.05&&b.nodes.some(n=>projectMotor(n,m,true))))return;
    b.sleeping=false;b.quiet=0;
  }
  const ground=sim.surfaces.support(center.x,center.z,Math.min(b.floor+1.1,center.y+1.1),b.edge.yaw,b.edge);
  if(ground.edge)b.edge=ground.edge;
  // If a body leaves an elevated deck, lower support is reached by gravity.
  b.floor=ground.y;
  const surfaceY=ground.kind==='road'?(x,z)=>sim.city.roadElevation(ground.edge.road,x,z)
    :ground.kind==='water'?()=>ground.y:sim.city.elevation;
  const midY=surfaceY(center.x,center.z),cx=center.x,cz=center.z;
  const slopeX=surfaceY(cx+1,cz)-midY,slopeZ=surfaceY(cx,cz+1)-midY;
  for(const n of b.nodes){
    n.previous.copy(n.p);n.grounded=false;n.v.y-=9.81*dt;n.p.addScaledVector(n.v,dt);
  }
  for(let i=0;i<7;i++){
    for(const joint of b.links)constrain(joint);
    for(const n of b.nodes){
      for(const car of motors)projectMotor(n,car);
      const floor=b.floor+n.radius+(n.p.x-cx)*slopeX+(n.p.z-cz)*slopeZ;
      if(n.p.y<=floor+.0001){n.p.y=floor;n.grounded=true;}
    }
  }
  let moving=0,supported=false;
  for(const n of b.nodes){
    n.v.subVectors(n.p,n.previous).multiplyScalar(1/dt);
    // Resting contact damps tangent motion; free limbs retain their momentum.
    if(n.grounded){n.v.x*=Math.exp(-7.4*dt);n.v.z*=Math.exp(-7.4*dt);supported=true;}
    moving=Math.max(moving,n.v.lengthSq());
  }
  b.quiet=supported&&moving<.055**2?b.quiet+dt:0;
  b.sleeping=b.quiet>.45;
}
export function advanceFall(actor,sim,dt){
  const {body,bicycle}=actor.injury;
  stepBody(body,'hipL',sim,dt);
  if(bicycle){
    stepBody(bicycle,'rearHub',sim,dt);
    const f=bicycle.points.frontHub.p,r=bicycle.points.rearHub.p;
    const debris=bicycle.obstacle??={kind:'loose-bike',speed:0};
    debris.x=(f.x+r.x)/2;debris.z=(f.z+r.z)/2;debris.y=bicycle.floor;
    debris.yaw=Math.atan2(f.x-r.x,f.z-r.z);
  }
  const l=body.points.hipL.p,r=body.points.hipR.p;
  actor.x=(l.x+r.x)/2;actor.z=(l.z+r.z)/2;actor.y=body.floor;
}
