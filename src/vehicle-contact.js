export const vehicleProfiles = {
  ego: { width: 1.86, length: 4.65, radius: 0.335, axles: [-1.38,1.42] },
  car: { width: 1.84, length: 4.52, radius: 0.33, axles: [-1.34,1.35] },
  van: { width: 2.00, length: 5.65, radius: 0.38, axles: [-1.70,1.71] },
  bus: { width: 2.55, length: 11.85, radius: 0.48, axles: [-3.43,3.55] }
};

const bike={width:.65,length:1.9};
export function vehicleFootprint(kind){
  return vehicleProfiles[kind]||(kind==='bike'?bike:null);
}
const ego=vehicleProfiles.ego;
const eps=1e-8;

// Signed separation along the four rectangle axes. Negative means overlap.
export function bodyGap(p,actor,body,normal,moving=ego){
  const ux=Math.sin(p.yaw),uz=Math.cos(p.yaw),vx=Math.sin(actor.yaw),vz=Math.cos(actor.yaw);
  const dx=actor.x-p.x,dz=actor.z-p.z,cos=Math.abs(ux*vx+uz*vz),sin=Math.abs(ux*vz-uz*vx);
  const l=moving.length/2,w=moving.width/2,h=body.length/2,b=body.width/2;
  const along=dx*ux+dz*uz,side=dx*uz-dz*ux,otherAlong=dx*vx+dz*vz,otherSide=dx*vz-dz*vx;
  const frontGap=Math.abs(along)-l-h*cos-b*sin,sideGap=Math.abs(side)-w-h*sin-b*cos;
  const otherFrontGap=Math.abs(otherAlong)-h-l*cos-w*sin,otherSideGap=Math.abs(otherSide)-b-l*sin-w*cos;
  const gap=Math.max(frontGap,sideGap,otherFrontGap,otherSideGap);
  if(normal){
    if(gap===frontGap){normal.x=ux*Math.sign(along);normal.z=uz*Math.sign(along);}
    else if(gap===sideGap){normal.x=uz*Math.sign(side);normal.z=-ux*Math.sign(side);}
    else if(gap===otherFrontGap){normal.x=vx*Math.sign(otherAlong);normal.z=vz*Math.sign(otherAlong);}
    else{normal.x=vz*Math.sign(otherSide);normal.z=-vx*Math.sign(otherSide);}
  }
  return gap;
}

// Conservative signed distance along the separating body axes, in metres.
export function actorClearance(egoPose, actor){
  return bodyGap(egoPose,actor,vehicleFootprint(actor.kind) || {length:.55,width:.55});
}

// Sweep the driver's full body along a short lane segment. Include a second
// of motion for a road user still creeping out of the controlled area.
export function blocksLanePassage(from,to,driver,other,margin=.45){
  const moving=vehicleFootprint(driver.kind??'ego'),body=vehicleFootprint(other.kind??'ego');
  if(!moving||!body)return false;
  const dx=to[0]-from[0],dz=to[1]-from[1],distance=Math.hypot(dx,dz);
  if(distance<.01)return false;
  const travel=Math.max(0,other.speed);
  const path={x:(from[0]+to[0])/2,z:(from[1]+to[1])/2,yaw:Math.atan2(dx,dz)};
  const actor={x:other.x+Math.sin(other.yaw)*travel/2,z:other.z+Math.cos(other.yaw)*travel/2,yaw:other.yaw};
  return bodyGap(path,actor,{width:body.width,length:body.length+travel},null,
    {width:moving.width+2*margin,length:moving.length+distance+2*margin})<=0;
}
function approaching(previous,next,obstacleX,obstacleZ){
  const dx=next.x-previous.x,dz=next.z-previous.z;
  return (previous.x-obstacleX)*dx+(previous.z-obstacleZ)*dz< -eps;
}
// A moving NPC may have entered our footprint between ticks. Keep blocking
// deeper penetration while allowing the driver to unwind the existing overlap.
function blocks(before,after,inward){
  if(after>=0)return false;
  if(before>=0||after<before-eps)return true;
  return Math.abs(after-before)<=eps&&inward;
}
export function entersEgoClearance(previous,next,player){
  const moving=vehicleFootprint(previous.kind);
  // NPC lanes can bend or merge beside a stopped player. Check the actual
  // oriented bodies including rotation, and allow motion away from an overlap.
  const separation=p=>bodyGap(p,player,ego,null,moving)-.18;
  return blocks(separation(previous),separation(next),approaching(previous,next,player.x,player.z));
}
export function trafficImpactSpeed(previous,next,actor,dt){
  if(actor.kind==='pedestrian'||actor.kind==='bike'||Math.abs(actor.y-previous.y)>2.8)return null;
  const body=vehicleFootprint(actor.kind);
  if(!body)return null;
  const reach=(ego.length+body.length+ego.width+body.width)/2;
  if(Math.abs(actor.x-next.x)>reach||Math.abs(actor.z-next.z)>reach)return null;
  const normal={},after=bodyGap(next,actor,body,normal);
  if(after>=0||!blocks(bodyGap(previous,actor,body),after,approaching(previous,next,actor.x,actor.z)))return null;
  const vx=(next.x-previous.x)/dt-Math.sin(actor.yaw)*actor.speed;
  const vz=(next.z-previous.z)/dt-Math.cos(actor.yaw)*actor.speed;
  return Math.max(0,vx*normal.x+vz*normal.z);
}
export function trunkBlocks(previous,next,x,z){
  const gap=p=>{
    const ux=Math.sin(p.yaw),uz=Math.cos(p.yaw),dx=x-p.x,dz=z-p.z;
    const along=Math.abs(dx*ux+dz*uz)-ego.length/2,side=Math.abs(dx*uz-dz*ux)-ego.width/2;
    return Math.hypot(Math.max(along,0),Math.max(side,0))+Math.min(Math.max(along,side),0)-.14;
  };
  const after=gap(next);
  return after<0&&(!previous||blocks(gap(previous),after,approaching(previous,next,x,z)));
}
