// Evaluator geometry in ego-right / ego-forward metres at camera exposure.
import {junctionHull,laneCount,laneOffset,pointAt,roadLayout,sectionPoint} from '../../src/road-profile.js';
import {signalState} from '../../src/traffic-signals.js';
import {vehicleProfiles} from '../../src/vehicle-contact.js';

// Evaluate the bumper in the episode which produced the camera exposure.
// Use the two ends of the painted bar, including any taper at this station.
export function routeSignalCrossings(sim){
  const bars=[...new Set(sim.route)].filter(edge=>edge.light).map(edge=>{
    const half=roadLayout(edge.road).pitch/2,t=edge.light.t;
    const [x,z]=pointAt(edge,t,laneOffset(edge,0)-half+.12);
    const [rightX,rightZ]=pointAt(edge,t,laneOffset(edge,laneCount(edge)-1)+half-.12);
    const dx=rightX-x,dz=rightZ-z,length=Math.hypot(dx,dz);
    const ux=dx/length,uz=dz/length,sign=Math.sign(uz*edge.ux-ux*edge.uz);
    return {edge,x,z,length,ux,uz,nx:sign*uz,nz:-sign*ux,y:sim.city.roadElevation(edge.road,x,z,edge.segment.index)};
  });
  function nose(){
    const e=sim.ego,half=vehicleProfiles.ego.length/2;
    return [e.x+half*Math.sin(e.yaw),e.z+half*Math.cos(e.yaw)];
  }
  let previous=nose();
  return events=>{
    const next=nose();
    for(const b of bars){
      const dx=previous[0]-b.x,dz=previous[1]-b.z;
      const before=dx*b.nx+dz*b.nz,after=(next[0]-b.x)*b.nx+(next[1]-b.z)*b.nz;
      if(before>=0||after<0||Math.abs(sim.ego.y-b.y)>3||Math.cos(sim.ego.yaw-b.edge.yaw)<.7)continue;
      const t=-before/(after-before);
      const along=(dx+t*(next[0]-previous[0]))*b.ux+(dz+t*(next[1]-previous[1]))*b.uz;
      if(along>=0&&along<=b.length)events.push({frame:sim.frame,odometerM:sim.ego.odometer,
        wayId:b.edge.road.wayId,aspect:signalState(b.edge,sim.signalTime)});
    }
    previous=next;
  };
}

export function referenceGeometry(sim, {trafficOnly=false}={}){
  const net=sim.net,roadElevation=sim.city.roadElevation;
  const ego=sim.ego,s=Math.sin(ego.yaw),c=Math.cos(ego.yaw);
  const local=([x,z])=>[(z-ego.z)*s-(x-ego.x)*c,(x-ego.x)*s+(z-ego.z)*c];
  const actors=[];
  for(const a of sim.actors){
    const center=local([a.x,a.z]);
    if(Math.abs(center[0])>24 || center[1]<-17 || center[1]>45 || Math.abs(a.y-ego.y)>5)continue;
    const body=vehicleProfiles[a.kind] || (a.kind==='bike'?{width:.65,length:1.9}:{width:.55,length:.55});
    actors.push({actorId:a.id,kind:a.kind,center,axisDeg:(ego.yaw-a.yaw)*180/Math.PI,widthM:body.width,lengthM:body.length});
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
  if(trafficOnly){
    const stopControls=[];
    const nearby=new Set(net.nearby(ego.x,ego.z).map(e=>e.b).filter(n=>n.stop&&!n.signal));
    for(const node of nearby){
      const center=local([node.x,node.z]);
      if(center[1]<0||Math.hypot(...center)>65)continue;
      stopControls.push({node:node.id,center,onRoute:node.in.some(e=>routeEdges.has(e))});
    }
    const fallen=[];
    for(const a of sim.actors){
      if(!a.injury?.body||Math.abs(a.y-ego.y)>5)continue;
      const person=local([a.x,a.z]),bike=a.injury.bicycle?.obstacle;
      const bicycle=bike?local([bike.x,bike.z]):null;
      if([person,bicycle].every(p=>!p||Math.hypot(...p)>55))continue;
      fallen.push({actorId:a.id,personId:bicycle?a.id+':rider':a.id,person,bicycle,
        outcome:a.injury.outcome,resting:a.injury.body.sleeping});
    }
    return {schema:'westward.evaluator-traffic.v2',frame:sim.frame,actors,signals,stopControls,fallen};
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
  return {frame:sim.frame,observerPose:{x:ego.x,z:ego.z,yawRad:ego.yaw},actors,pavement,laneLines,signals};
}


export function contactOutcomes(sim,from){
  return sim.safety.current.events.slice(from).map(e=>({
    frame:e.frame,type:e.type,vehicleId:e.vehicleId,personId:e.personId,outcome:e.outcome,dismounted:e.dismounted
  }));
}
