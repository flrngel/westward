import {laneOffset,allowedLanes} from '/src/road-profile.js';
import {drive} from '/src/traffic.js';
export function install(s,routeId=2){
  s.selectRoute(routeId);const e=s.ego, route=s.route, lane=allowedLanes(e.edge).at(-1);
  Object.assign(e,{kind:'car',lane,offset:laneOffset(e.edge,lane),desired:12,plan:route.slice(1),decisionAt:0,mergeAt:0,cruise:12,cruiseRatio:.96});
  s.driveVehicle=dt=>{
    const x=e.x,z=e.z;drive(s,e,dt);
    if(s.surfaces.tunnelWallContact(e.before,e))
      throw Error('Scripted vehicle intersected a tunnel wall at simulation second '+s.elapsed.toFixed(2));
    e.odometer+=Math.hypot(e.x-x,e.z-z);
    s.setSupport({kind:'road',edge:e.edge,t:e.t,y:e.y});
    if(route[s.routeIndex]!==e.edge){const n=route.indexOf(e.edge,s.routeIndex);if(n>=0)s.routeIndex=n;}
  };
}
export function ahead(s,limit=110){
  const e=s.ego,way=new Set();let dist=-e.t*e.edge.length;
  for(let j=s.routeIndex;dist<limit+15&&j<s.route.length;j++){let k=s.route[j];way.add(k);dist+=k.length;}
  return s.actors.filter(a=>{
    if(!['car','van','bus'].includes(a.kind)||!way.has(a.edge))return false;
    const dx=a.x-e.x,dz=a.z-e.z,u=Math.sin(e.yaw),v=Math.cos(e.yaw),along=dx*u+dz*v;
    return along>2&&along<limit&&Math.abs(dx*v-dz*u)<along*.4663&&Math.cos(a.yaw-e.yaw)>.65;
  });
}
