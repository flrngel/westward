import {allowedLanes,laneFits,laneOffset,pavementHeight,pointAt} from './road-profile.js';
import {clamp,project,roadWidth} from './road-utils.js';
import {vehicleProfiles} from './vehicle-contact.js';

// A manual tow searches legal lane centres on the same road level. Evaluate
// the full nearby population, including a fallen rider's separated bicycle.
function occupied(sim,pose){
  const obstacles=[];
  for(const actor of sim.actors){
    obstacles.push(actor);
    if(actor.injury?.bicycle?.obstacle)obstacles.push(actor.injury.bicycle.obstacle);
  }
  return obstacles.some(actor=>{
    if(Math.abs(actor.y-pose.y)>2.4)return false;
    const radius=(vehicleProfiles[actor.kind]?.length??(actor.kind==='pedestrian'?0.8:1.9))/2;
    return Math.hypot(actor.x-pose.x,actor.z-pose.z)<3.2+radius;
  });
}

export function recoveryPose(sim,anchor,minimumDistance=0){
  const root=anchor.edge;
  // Use the last supporting deck as the reference even after a fall onto
  // another street below a bridge. Prefer its direction of travel.
  const referenceY=sim.city.roadElevation(root.road,anchor.x,anchor.z,root.segment.index);
  const candidates=[];
  for(const edge of sim.net.nearby(anchor.x,anchor.z)){
    if(!edge.drivable||edge.ux*root.ux+edge.uz*root.uz<0)continue;
    const hit=project(edge,anchor.x,anchor.z);
    if(hit.dist>55)continue;
    const endMargin=node=>node.isJunction||node.signal||node.stop||node.crossing?roadWidth(edge.road)/2+3:2.5;
    const from=endMargin(edge.a),to=edge.length-endMargin(edge.b);
    if(to<from)continue;
    for(const lane of allowedLanes(edge)){
      const offset=laneOffset(edge,lane);
      for(const step of [0,-7,7,-15,15,-28,28]){
        const t=clamp(hit.t*edge.length+step,from,to)/edge.length;
        if(!laneFits(edge,t,lane,vehicleProfiles.ego.width+.3))continue;
        const [x,z]=pointAt(edge,t,offset);
        const distance=Math.hypot(x-anchor.x,z-anchor.z);
        if(distance>60||distance<minimumDistance)continue;
        const y=pavementHeight(edge,x,z,sim.city.roadElevation);
        if(y===null||Math.abs(y-referenceY)>3)continue;
        const a=pointAt(edge,Math.max(0,t-.001),offset),b=pointAt(edge,Math.min(1,t+.001),offset);
        const yaw=Math.atan2(b[0]-a[0],b[1]-a[1]);
        candidates.push({x,y,z,t,edge,yaw,score:distance+(edge===root?0:edge.road.name===root.road.name?3:20)});
      }
    }
  }
  candidates.sort((a,b)=>a.score-b.score);
  return candidates.find(pose=>{
    if(occupied(sim,pose))return false;
    if(!pose.edge.road.tunnel&&(sim.surfaces.buildingContact(null,pose)||sim.city.treeContact?.(null,pose)))return false;
    const c=Math.cos(pose.yaw),s=Math.sin(pose.yaw);
    for(const axle of vehicleProfiles.ego.axles)for(const side of [-.88,.88]){
      const y=pavementHeight(pose.edge,pose.x+axle*s+side*c,pose.z+axle*c-side*s,sim.city.roadElevation);
      if(y===null||Math.abs(y-pose.y)>.55)return false;
    }
    return true;
  });
}

export function readRoadAnchor(net,params){
  const match=/^(\d+),(\d+),(0(?:\.\d+)?|1(?:\.0+)?)$/.exec(params.get('near')??'');
  if(!match)return null;
  const edge=net.nodes.get(Number(match[1]))?.out.find(e=>e.drivable&&e.b.id===Number(match[2]));
  if(!edge)return null;
  const [x,z]=pointAt(edge,Number(match[3]));
  return {x,z,edge};
}
