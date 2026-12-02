// Evaluator geometry in ego-right / ego-forward metres at camera exposure.
import {junctionHull,laneOffset,pointAt,sectionPoint} from '../../src/road-profile.js';
import {signalState} from '../../src/traffic-signals.js';
import {vehicleProfiles} from '../../src/vehicle-contact.js';

export function referenceGeometry(sim){
  const net=sim.net,roadElevation=sim.city.roadElevation;
  const ego=sim.ego,s=Math.sin(ego.yaw),c=Math.cos(ego.yaw);
  const local=([x,z])=>[(z-ego.z)*s-(x-ego.x)*c,(x-ego.x)*s+(z-ego.z)*c];
  const actors=[];
  for(const a of sim.actors){
    const center=local([a.x,a.z]);
    if(Math.abs(center[0])>24 || center[1]<-17 || center[1]>45 || Math.abs(a.y-ego.y)>5)continue;
    const body=vehicleProfiles[a.kind] || (a.kind==='bike'?{width:.65,length:1.9}:{width:.55,length:.55});
    actors.push({kind:a.kind,center,axisDeg:(ego.yaw-a.yaw)*180/Math.PI,widthM:body.width,lengthM:body.length});
  }
  const signals=[],routeEdges=new Set(sim.route.slice(Math.max(0,sim.routeIndex-4),sim.routeIndex+18));
  for(const edge of net.nearby(ego.x,ego.z,2)){
    const light=edge.light;
    if(!light)continue;
    const center=local(light.head);
    if(center[1]<0 || Math.hypot(...center)>120)continue;
    const stopLine=local(pointAt(edge,light.t,laneOffset(edge,0)));
    signals.push({center,stopLine,aspect:signalState(edge,sim.signalTime),
      facingDeg:(ego.yaw-light.entry.yaw)*180/Math.PI,
      onRoute:routeEdges.has(edge)});
  }
  const pavement=[],laneLines=[],seen=new Set(),intersections=new Set();
  for(const e of net.nearby(ego.x,ego.z)){
    const p=e.segment;
    if(seen.has(p))continue;
    seen.add(p);
    const t=Math.min(1,Math.max(0,((ego.x-e.a.x)*e.ux+(ego.z-e.a.z)*e.uz)/e.length));
    const x=e.a.x+t*e.dx,z=e.a.z+t*e.dz;
    if(Math.hypot(x-ego.x,z-ego.z)>55 || Math.abs(roadElevation(e.road,x,z,p.index)-ego.y)>5)continue;
    const stations=[...new Set([0,1,...p.cuts,...Array.from({length:Math.ceil(p.length/3)},(_,i)=>i/Math.ceil(p.length/3))])].sort((a,b)=>a-b);
    let previous;
    for(const at of stations){
      const row=[-p.base.half,p.base.half].map(d=>local(sectionPoint(p,at,d)));
      if(previous)pavement.push([previous[0],previous[1],row[1],row[0]]);
      previous=row;
    }
    const base=p.base;
    for(let i=0;i<=base.left+base.center+base.right;i++){
      const offset=base.lo+i*base.pitch;
      laneLines.push(stations.map(t=>local(sectionPoint(p,t,offset))));
    }
    // Junctions are indexed by segment end. A junction only at end 1 leaves slot 0 empty.
    for(const j of p.junctions||[])if(j && !intersections.has(j)){
      intersections.add(j);pavement.push(junctionHull(j).map(local));
    }
  }
  return {frame:sim.frame,actors,pavement,laneLines,signals};
}
