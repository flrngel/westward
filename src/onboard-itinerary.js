// Static route points relative to the named start. Construct at trip planning time.
import {speedLimit} from './road-utils.js';
import {laneCount} from './road-profile.js';
import {streetName} from './navigation.js';
import {routePoint,routeStations} from './route-geometry.js';

export function onboardItinerary(route,start){
  const points=[],lights=[],junctions=[];
  function local(x,z){
    const dx=x-start.x,dz=z-start.z;
    return [dz*Math.sin(start.yaw)-dx*Math.cos(start.yaw),dx*Math.sin(start.yaw)+dz*Math.cos(start.yaw)];
  }
  function junctionArms(node){
    const arms=new Map();
    for(const segment of [...node.in,...node.out]){
      const outgoing=segment.a===node,other=outgoing?segment.b:segment.a;
      let arm=arms.get(other);
      if(!arm){
        const t=Math.min(1,18/Math.max(.1,segment.length));
        arm={street:streetName(segment),start:local(node.x,node.z),
          end:local(node.x+t*(other.x-node.x),node.z+t*(other.z-node.z)),inLanes:0,outLanes:0};
        arms.set(other,arm);
      }
      arm[outgoing?'outLanes':'inLanes']=laneCount(segment);
    }
    return [...arms.values()];
  }
  for(const [index,edge] of route.edges.entries()){
    const low=index===0?route.startT:0,high=index===route.edges.length-1?route.endT:1;
    const count=Math.max(1,Math.ceil((high-low)*edge.length/2));
    const stations=new Set(routeStations(route,index));
    for(let i=0;i<=count;i++)stations.add(low+(high-low)*i/count);
    if(edge.light)stations.add(edge.light.t);
    for(const t of [...stations].sort((a,b)=>a-b)){
      if(t<low||t>high)continue;
      const [right,forward]=local(...routePoint(route,index,t));
      const last=points.at(-1),gap=last?Math.hypot(right-last[1],forward-last[2]):0;
      const station=last?last[0]+gap:0;
      if(edge.light&&t===edge.light.t)lights.push(station);
      if(t===1&&edge.b.isJunction){
        const crossing=[...new Set([...edge.b.in,...edge.b.out].map(streetName))].filter(name=>name&&name!==streetName(edge));
        if(crossing.length)junctions.push({station,crossing,arms:junctionArms(edge.b)});
      }
      if(!last||gap>.03)points.push([station,right,forward,speedLimit(edge.road),streetName(edge)]);
    }
  }
  return {points,lights,junctions};
}
