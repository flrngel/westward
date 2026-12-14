import {itinerary} from '../../src/navigation.js';
import {prepareRouteGeometry,routePoint} from '../../src/route-geometry.js';

// A section is a new episode with fresh traffic and a navigation route to Nike.
// Its station always refers to the original route measured along map edges.
export function startModelRoute(sim,seed,station=0){
  if(!Number.isFinite(station)||station<0)throw Error('Invalid route start station');
  sim.reset('burnside','nike',seed);
  sim.selectRoute(2);
  const full=sim.choices[2];
  if(!station)return {start:sim.net.spawn(sim.origin),route:full};
  if(station>=full.meters)throw Error('Route start is beyond the destination');
  let remaining=station;
  for(const [i,edge] of full.edges.entries()){
    const lo=i===0?full.startT:0,hi=i===full.edges.length-1?full.endT:1;
    const length=(hi-lo)*edge.length;
    if(remaining>=length){remaining-=length;continue;}
    const t=lo+remaining/edge.length,[x,z]=routePoint(full,i,t);
    const a=routePoint(full,i,Math.max(lo,t-0.5/edge.length));
    const b=routePoint(full,i,Math.min(hi,t+0.5/edge.length));
    const start={edge,t,x,z,yaw:Math.atan2(b[0]-a[0],b[1]-a[1])};
    const route=prepareRouteGeometry(itinerary(full.edges.slice(i),t,full.endT),start,sim.goal);
    sim.reset('burnside','nike',seed,{start,choices:[route],goal:sim.goal,index:0});
    return {start,route};
  }
  throw Error('Could not locate route start');
}
