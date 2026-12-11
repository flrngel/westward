// Privileged training demonstration only. No inference module imports this driver.
import {track} from './teacher_steering.mjs';
// Detached offline controller for comparing the behavior of physically simulated queues.
// Both branches use exactly this controller. It never acts in a scored D1 drive.
export function road(itinerary,start){
 const sn=Math.sin(start.yaw),cs=Math.cos(start.yaw),p=itinerary.points.map(([s,r,f,cap])=>[s,start.x+sn*f-cs*r,start.z+cs*f+sn*r,cap]);
 const minmax=(v,a,b)=>Math.max(a,Math.min(b,v)),runs={'-1':[],1:[]};
 for(const w of itinerary.mapWays){for(const side of w.shifts){const a=runs[side],last=a.at(-1);if(last&&Math.abs(last[1]-w.range[0])<.06)last[1]=w.range[1];else a.push([...w.range,w.pitch]);}}
 function index(s){let a=0,b=p.length-1;while(b-a>1){let m=(a+b)>>1;if(p[m][0]>s)b=m;else a=m}return a}
 function at(s){const i=index(s),a=p[i],b=p[i+1],u=minmax((s-a[0])/Math.max(.01,b[0]-a[0]),0,1);return [a[1]+u*(b[1]-a[1]),a[2]+u*(b[2]-a[2]),a[3],Math.atan2(b[1]-a[1],b[2]-a[2])]}
 function project(x,z,idx,lo=-12,hi=75){
  let d=Infinity,st,side,yaw,ix;
  for(let i=Math.max(0,idx+lo);i<=Math.min(p.length-2,idx+hi);i++){const a=p[i],b=p[i+1],dx=b[1]-a[1],dz=b[2]-a[2],dd=dx*dx+dz*dz,ux=x-a[1],uz=z-a[2],u=minmax((ux*dx+uz*dz)/Math.max(.00001,dd),0,1),rem=(ux-dx*u)**2+(uz-dz*u)**2;
  if(rem<d){d=rem;st=a[0]+u*(b[0]-a[0]);side=(uz*dx-ux*dz)/Math.max(.001,Math.sqrt(dd));yaw=Math.atan2(dx,dz);ix=i;}}
  return {s:st,side,yaw,ix,dist:Math.sqrt(d)}
 }
 const turns=[];for(let i=9;i<p.at(-1)[0]-9;i+=3){
   const a=at(i-8),b=at(i),c=at(i+8);const h1=Math.atan2(b[0]-a[0],b[1]-a[1]),h2=Math.atan2(c[0]-b[0],c[1]-b[1]);
   if(Math.abs(Math.atan2(Math.sin(h2-h1),Math.cos(h2-h1)))>.82 && (!turns.length || i-turns.at(-1)>20))turns.push(i);
 }
 return {p,index,at,project,turnAhead:(s)=>{const a=turns.find(t=>t>s-5);return a==null?Infinity:a-s},span:(s,side)=>side?(runs[side].find(v=>v[0]-.02<=s&&s<v[1])||[s,s,3.2]):[0,Infinity,0]}
}
export function trial(sim,road,startStation,side,mod,seconds=13,mode=0,steering=false,tape=null,bias=0,turnPace=Infinity,queueSpace=0,approachLimit=null){
 const {vehicleProfiles,referenceGeometry,routeSignalCrossings}=mod;
 const audit=routeSignalCrossings(sim);const e=sim.ego; const startFrame=sim.frame,originalCount=sim.safety.current.counts.contacts;let red=0,off=0,minimumRear=120,minimumFront=120,redStop=false,previouslyClear=false;
 const cap=(x,a,b)=>Math.max(a,Math.min(b,x));let center=road.project(e.x,e.z,road.index(startStation),-8,8),start=center.s,idx=center.ix,endSpan=road.span(start,side),width=endSpan[2];
 const turn=road.turnAhead(start);if(side && Math.abs(center.side-side*width)>.75 && turn<Math.max(62.,12*e.speed+22))return {invalid:"cannot complete the pass before a sharp turn"};
 const already=side!==0&&Math.abs(center.side-side*width)<.75;
 let phaseStart=start, from=center.side,to=side*width+bias,run=cap(Math.max(13.,Math.abs(e.speed)*3.2,Math.abs(to-from)*4.5),13.,53.);let settleAt=null;let settled=false,minTargetLaneRoom=Infinity;const reach=Math.min(seconds,Math.max(6,((endSpan[1]-start)-12)/Math.max(2,e.speed)));
 if(side&&!already&&endSpan[1]-start<Math.max(65,e.speed*8))return {invalid:'lane too short'};
 if(approachLimit?.nativeReach)run=approachLimit.nativeReach(to-from);
 let returned=false,hasPassed=false,mergeWait=0;const sh=st=>{let u=cap((st-phaseStart)/run,0,1);return from+(to-from)*u*u*(3-2*u)};
 function point(st){const [x,z,lim,ya]=road.at(st);return [x-sh(st)*Math.cos(ya),z+sh(st)*Math.sin(ya),lim,ya]}
 let paceAtStart=e.speed;
 for(let k=0;k<Math.ceil(seconds*5)&&!sim.disabled&&!sim.arrived&&!e.collisions;k++){
  center=road.project(e.x,e.z,idx,-7,12);idx=center.ix;const st=center.s;const v=Math.max(0,e.speed);
  if(side&&!returned&&st>endSpan[1]-3){return {invalid:'left a taper before returning'}}
  if(side&&!returned&&settled && !approachLimit?.holdLane && (endSpan[1]-st<Math.max(36.,v*6.5+v*v/7.) || road.turnAhead(st)<Math.max(60.,9*v+18))){
   let slot=true;
   for(const other of sim.actors){
    if(Math.abs(other.y-e.y)>3.3||Math.hypot(other.x-e.x,other.z-e.z)>62)continue;
    const b=road.project(other.x,other.z,idx,-40,65),long=b.s-st,shape=vehicleProfiles[other.kind]??{width:.7,length:1.9},a=b.yaw-other.yaw;
    const u=Math.max(0,(other.speed||0)*Math.cos(a)),w=.5*(Math.abs(Math.cos(a))*shape.width+Math.abs(Math.sin(a))*shape.length),l=.5*(Math.abs(Math.sin(a))*shape.width+Math.abs(Math.cos(a))*shape.length);
    if(Math.abs(b.side)>1.12+w)continue;
    if(long+l> -2.33-2.7-1.2*Math.max(0,u-v)&&long-l < 2.33+3+.75*v+Math.max(0,v*v/7.6-u*u/12.)){slot=false;break}
   }
   if(slot){returned=true;phaseStart=st;from=center.side;to=0;run=Math.max(12,Math.abs(v)*2.8,4.5*Math.abs(from));}
   else mergeWait+=.2;
  }
  if(k>3&&Math.abs(center.side-sh(st))>1.45){return {invalid:'reference left its legal lane'};}
  if(!settled && Math.abs(center.side-to)<.57){settleAt={s:st-start,t:k*.2,sideTravel:Math.abs(to-from)}};settled ||= Math.abs(center.side-to)<.57;
  const look=cap(4.2+.52*v,4.5,13),[tx,tz]=point(st+look),dx=tx-e.x,dz=tz-e.z;const xr=dz*Math.sin(e.yaw)-dx*Math.cos(e.yaw),zf=dx*Math.sin(e.yaw)+dz*Math.cos(e.yaw)+1.38;
  const pursuit=cap(Math.atan(2*2.8*xr/Math.max(1,xr*xr+zf*zf))*180/Math.PI*14.5/450,-1,1);
  const predicted=steering?track(e,road,st,idx,sh,pursuit):{steer:pursuit,cap:Infinity};
  const steer=predicted.steer;
  let target=Math.min(turnPace,predicted.cap,Math.min(40,road.at(st)[2])*.44704);
  if(side&&!returned)target=Math.min(target,Math.sqrt(6.4*Math.max(0,endSpan[1]-st-17-.32*v)));
  for(const a of [0,6,15,30]){const p=point(st+a),q=point(st+a+3),r=point(st+a+6),ax=q[0]-p[0],az=q[1]-p[1],bx=r[0]-q[0],bz=r[1]-q[1];const turn=Math.atan2(ax*bz-az*bx,ax*bx+az*bz);target=Math.min(target,Math.sqrt(2.1/Math.max(.001,Math.abs(turn)/3)+4.2*Math.max(0,a-3)));}
  let gap=Infinity,leader=0,vrisk=Infinity,rearGap=Infinity;
  for(const car of sim.actors){
   if(Math.abs(car.y-e.y)>3.5||Math.hypot(car.x-e.x,car.z-e.z)>83)continue;
   const a=road.project(car.x,car.z,idx,-36,100);if(a.dist>13)continue;
   const z=a.s-st;const shape=vehicleProfiles[car.kind]??(car.kind==='bike'?{width:.65,length:1.9}:{width:.7,length:.7}),ang=a.yaw-car.yaw,si=Math.abs(Math.sin(ang)),co=Math.abs(Math.cos(ang));const w=.5*(si*shape.length+co*shape.width),l=.5*(co*shape.length+si*shape.width);
   const near=Math.abs(a.side-sh(st+Math.max(0,z)))<1.08+w,receiving=Math.abs(a.side-to)<1.06+w,u=Math.max(0,(car.speed||0)*Math.cos(ang));
   if(receiving&&z<2&&z> -24)rearGap=Math.min(rearGap,-z-l-2.33);
   if(near&&z>0){const front=z-l-2.33;if(front<gap){gap=front;leader=u}if(car.kind==='pedestrian'||car.kind==='bike')vrisk=Math.min(vrisk,front)}
   if(side&&k<4&&receiving&&Math.abs(a.side-center.side)>1.5&&z<=2&&z> -Math.max(7,1.1*(u-v)+6))return {invalid:'unsafe adjacent rear gap'};
  }
  minimumRear=Math.min(minimumRear,rearGap);minimumFront=Math.min(minimumFront,gap);
  if(Number.isFinite(gap)){target=Math.min(target,Math.max(0,leader+.68*(gap-2.7-queueSpace-(mode===1?1.05:1.28)*leader)),Math.max(0,Math.sqrt((3.4*.55)**2+leader**2+6.8*Math.max(0,gap-2.7))-3.4*.55))}
  let line=Infinity;const scene=referenceGeometry(sim,{trafficOnly:true});
  for(const a of scene.signals){
    if(!a.onRoute||a.aspect==='green')continue;
    const [ax,az]=a.stopLine,sn=Math.sin(e.yaw),cs=Math.cos(e.yaw);
    const stop=road.project(e.x+sn*az-cs*ax,e.z+cs*az+sn*ax,idx,-5,115),ahead=stop.s-st;
    const headYaw=e.yaw-a.facingDeg*Math.PI/180;
    if(ahead>=-.25&&ahead<110&&stop.dist<5.0&&Math.cos(stop.yaw-headYaw)>.72)line=Math.min(line,ahead-3.3);
  }
  for(const b of scene.stopControls)if(b.onRoute&&b.center[1]>0&&Math.abs(b.center[0])<7&&!redStop){line=Math.min(line,b.center[1]-4.3);if(v<.2&&line<1.7)redStop=true;}
  if(Number.isFinite(line))target=Math.min(target,Math.sqrt(6.8*Math.max(0,line-.2*v)));
  if(approachLimit)target=Math.min(target,approachLimit(st,v,center));
  if(mode===2)target=0;
  let a=cap((target-v)*(target>v?2.4:1.2),-6.4,3.55);
  if(v>leader&&Number.isFinite(gap)){let b=3.8*.55;let maxV=Math.max(0,Math.sqrt(b*b+7.6*Math.max(0,gap-2.7+leader**2/12-.1*v))-b);a=Math.min(a,(maxV-v)/.2)}
  if(approachLimit?.acceleration)a=Math.min(a,approachLimit.acceleration(st,v,center));
  const force=a-9.81*Math.sin(e.pitch)+.92+.0024*v*v;
  const command={steer,throttle:target>.08?cap(force/(.92+4.8*Math.max(.18,1-v/54)),0,.95):0,brake:target>.08||v>.15?cap(-force/8.5,0,1):.92,indicator:side&&Math.abs(center.side-to)>.5?(side<0?'left':'right'):'off'};tape?.push([sim.frame,command]);sim.command(command);
  for(let j=0;j<12&&!sim.disabled&&!sim.arrived;j++){sim.step(1/60);const events=[];audit(events);red+=events.filter(q=>q.aspect==='red').length;off+=e.motion==='road'?0:1;}
 }
 center=road.project(e.x,e.z,idx,-8,13);
 return {progress:center.s-start,endSpeed:e.speed,settled,settleAt,returned,mergeWait,frames:sim.frame-startFrame,collisions:e.collisions,contacts:sim.safety.current.counts.contacts-originalCount,red,off,disabled:sim.disabled,minimumFront,minimumRear};
}
