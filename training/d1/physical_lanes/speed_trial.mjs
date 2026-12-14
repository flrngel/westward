function bodyGap(p,actor,body,normal,moving){
  const ux=Math.sin(p.yaw),uz=Math.cos(p.yaw),vx=Math.sin(actor.yaw),vz=Math.cos(actor.yaw);
  const dx=actor.x-p.x,dz=actor.z-p.z,cos=Math.abs(ux*vx+uz*vz),sin=Math.abs(ux*vz-uz*vx);
  const l=moving.length/2,w=moving.width/2,h=body.length/2,b=body.width/2;
  const along=dx*ux+dz*uz,side=dx*uz-dz*ux,otherAlong=dx*vx+dz*vz,otherSide=dx*vz-dz*vx;
  const frontGap=Math.abs(along)-l-h*cos-b*sin,sideGap=Math.abs(side)-w-h*sin-b*cos;
  const otherFrontGap=Math.abs(otherAlong)-h-l*cos-w*sin,otherSideGap=Math.abs(otherSide)-b-l*sin-w*cos;
  const gap=Math.max(frontGap,sideGap,otherFrontGap,otherSideGap);
  return gap;
}


// Detached comparison of two fixed speed requests with identical recorded steering.
export function speedTrial(sim,j,boost,{vehicleProfiles,routeSignalCrossings}){
 const e=sim.ego, frame=sim.frame, odo=e.odometer, start=sim.safety.current.counts.contacts, clip=(x,a,b)=>Math.max(a,Math.min(b,x));
 const audit=routeSignalCrossings(sim);let events=[],off=0,nearestMotor=120,nearestPerson=120,bodyClearance=120;
 for(const steer of j.steering){
  const v=e.speed,target=boost?j.target:j.nominal;
  const a=clip((target-v)*(target>=5&&target>v?2.4:1.2),-3.2,3.55);
  const force=a-9.81*Math.sin(e.pitch)+.92+.0024*v*v;
  sim.command({steer,throttle:target>.1?clip(force/(.92+4.8*Math.max(.18,1-Math.abs(v)/54)),0,.95):0,brake:target>.1||v>.15?clip(-force/8.5,0,1):.92});
  for(let i=0;i<12&&!sim.disabled&&!sim.arrived;i++){
   sim.step(1/60);audit(events);off+=e.motion!=='road';
   const sn=Math.sin(e.yaw),cs=Math.cos(e.yaw);
   for(const c of sim.actors){if(Math.abs(c.y-e.y)>3.)continue;const dx=c.x-e.x,dz=c.z-e.z,z=dx*sn+dz*cs,x=dz*sn-dx*cs;if(z<0||z>120||Math.abs(x)>18)continue;
    const a=c.yaw-e.yaw,shape=vehicleProfiles[c.kind]??(c.kind==='bike'?{length:1.9,width:.65}:{length:.65,width:.65}),w=.5*(Math.abs(Math.cos(a))*shape.width+Math.abs(Math.sin(a))*shape.length),l=.5*(Math.abs(Math.cos(a))*shape.length+Math.abs(Math.sin(a))*shape.width);
    bodyClearance=Math.min(bodyClearance,bodyGap(e,c,shape,null,vehicleProfiles.ego));
    if(Math.abs(x)<w+1.15){let gap=z-l-2.33;if(c.kind==='pedestrian'||c.kind==='bike')nearestPerson=Math.min(nearestPerson,gap);else nearestMotor=Math.min(nearestMotor,gap)}
   }
  }
 }
 return {progress:e.odometer-odo,frames:sim.frame-frame,disabled:sim.disabled,contacts:sim.safety.current.counts.contacts-start,collisions:e.collisions,red:events.filter(q=>q.aspect==='red').length,off,nearestMotor,nearestPerson,bodyClearance};
}
