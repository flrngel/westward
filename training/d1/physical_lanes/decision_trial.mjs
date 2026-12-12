// A training-only intervention from an authentic native two-choice decision.
export function decisionTrial(sim,road,j,boost,{vehicleProfiles,routeSignalCrossings}){
 if(!j.preview?.length||!(j.target>=0)||j.preview.some(p=>p.length!==2||!p.every(Number.isFinite)))throw Error('Invalid decision preview');
 const e=sim.ego,frame=sim.frame,odo=e.odometer,start=sim.safety.current.counts.contacts, ox=e.x,oz=e.z,oh=e.yaw,idx=road.index(j.station),clip=(x,a,b)=>Math.max(a,Math.min(b,x));
 const audit=routeSignalCrossings(sim);let events=[],off=0,minimum=120,drift=0,minPerson=120,peak=0,earlyProgress=0;const hold=j.holdTicks??6,terminal=j.terminalTicks??16;if(![0,16,26].includes(terminal)||![1,4,6,11].includes(hold)||((hold===1)!==Boolean(j.initialControl)))throw Error('Unexpected commitment length');let k=0;
 for(let tick=0;tick<hold+terminal;tick++){
  const v=e.speed,x=(e.z-oz)*Math.sin(oh)-(e.x-ox)*Math.cos(oh),z=(e.x-ox)*Math.sin(oh)+(e.z-oz)*Math.cos(oh),h=oh-e.yaw;
  const look=clip(4.2+.52*Math.abs(v),4.5,13),s=z+look*Math.cos(h),a=j.preview,w=a.findIndex(pt=>pt[1]>=s);
  let targetX=w<0?a.at(-1)[0]:w===0?a[0][0]:a[w-1][0]+(s-a[w-1][1])*(a[w][0]-a[w-1][0])/(a[w][1]-a[w-1][1]);
  const dx=targetX-x,dz=s-z,steer=clip(Math.atan(2*2.8*(dx*Math.cos(h)-dz*Math.sin(h))/Math.max(1,dx*dx+dz*dz))*180/Math.PI*14.5/450,-1,1);
  let target=j.target;
  if(j.stop!==null)target=Math.min(target,Math.sqrt(5.4*Math.max(0,j.stop-3.0-z-.25*v)));
  const moving=boost&&k<hold,acc=moving?clip((target-v)*(target>=5&&target>v?2.4:1.2),-3.2,3.55):-4.2;
  const force=acc-9.81*Math.sin(e.pitch)+.92+.0024*v*v;
  sim.command(k===0&&j.initialControl?j.initialControl:{steer,throttle:moving&&target>.10?clip(force/(.92+4.8*Math.max(.18,1-Math.abs(v)/54)),0,.95):0,brake:(!moving||target<=.10)&&v<.1?.92:clip(-force/8.5,0,1)});
  for(let i=0;i<12&&!sim.disabled&&!sim.arrived;i++){
   sim.step(1/60);audit(events);off+=e.motion!=='road';
   const cen=road.project(e.x,e.z,idx,-20,25);drift=Math.max(drift,Math.abs(cen.side));
   for(const c of sim.actors){if(Math.abs(c.y-e.y)>3.1||Math.hypot(e.x-c.x,e.z-c.z)>68)continue;
    const p=vehicleProfiles[c.kind]??(c.kind==='bike'?{length:1.9,width:.65}:{length:.6,width:.6});const dx=c.x-e.x,dz=c.z-e.z;
    const ax=h=>[[Math.sin(h),Math.cos(h)],[-Math.cos(h),Math.sin(h)]],A=ax(e.yaw),B=ax(c.yaw);
    const project=(axes,half,axis)=>half.reduce((s,w,i)=>s+w*Math.abs(axes[i][0]*axis[0]+axes[i][1]*axis[1]),0);
    const sep=Math.max(...[...A,...B].map(u=>Math.abs(dx*u[0]+dz*u[1])-project(A,[2.33,.99],u)-project(B,[p.length/2,p.width/2],u)));
    minimum=Math.min(minimum,sep);if(c.kind==="pedestrian"||c.kind==="bike")minPerson=Math.min(minPerson,sep);
   }
  }
  peak=Math.max(peak,e.speed);if(k===hold-1)earlyProgress=e.odometer-odo;k++;
 }
 return {progress:e.odometer-odo,frames:sim.frame-frame,disabled:sim.disabled,contacts:sim.safety.current.counts.contacts-start,collisions:e.collisions,red:events.filter(q=>q.aspect==='red').length,off,minimum,minPerson,peak,earlyProgress,drift,endSpeed:e.speed};
}
