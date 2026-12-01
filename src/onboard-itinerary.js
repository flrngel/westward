// Static route points relative to the named start. Construct at trip planning time.
import {speedLimit} from './road-utils.js';
import {streetName} from './navigation.js';
import {routePoint,routeStations} from './route-geometry.js';

export function onboardItinerary(route,start){
  const points=[],lights=[];
  for(const [index,edge] of route.edges.entries()){
    const low=index===0?route.startT:0,high=index===route.edges.length-1?route.endT:1;
    const count=Math.max(1,Math.ceil((high-low)*edge.length/2));
    const stations=new Set(routeStations(route,index));
    for(let i=0;i<=count;i++)stations.add(low+(high-low)*i/count);
    if(edge.light)stations.add(edge.light.t);
    for(const t of [...stations].sort((a,b)=>a-b)){
      if(t<low||t>high)continue;
      const [x,z]=routePoint(route,index,t),dx=x-start.x,dz=z-start.z;
      const right=dz*Math.sin(start.yaw)-dx*Math.cos(start.yaw);
      const forward=dx*Math.sin(start.yaw)+dz*Math.cos(start.yaw);
      const last=points.at(-1),gap=last?Math.hypot(right-last[1],forward-last[2]):0;
      const station=last?last[0]+gap:0;
      if(edge.light&&t===edge.light.t)lights.push(station);
      if(!last||gap>.03)points.push([station,right,forward,speedLimit(edge.road),streetName(edge)]);
    }
  }
  return {points,lights};
}
