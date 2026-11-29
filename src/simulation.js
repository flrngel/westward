import { onCarriageway } from './road-profile.js';
import { signalState } from './network.js';
import { halfLength, TrafficGrid, populate, drive } from './traffic.js';
import { clamp, locations, roadWidth } from './road-utils.js';

const wrap = a=>Math.atan2(Math.sin(a),Math.cos(a));
const move = (a,b,d)=>a+clamp(b-a,-d,d);
const cell=(x,z)=>Math.floor(x/80)+','+Math.floor(z/80);
const neutral = ()=>({steer:0,throttle:0,brake:0,indicator:'off'});
function inside(x,z,p) {
  let result=false;
  for(let i=0,j=p.length-1;i<p.length;j=i++) {
    const [a,b]=p[i],[c,d]=p[j];
    if((b>z)!==(d>z) && x<(c-a)*(z-b)/(d-b)+a) result=!result;
  }
  return result;
}
export class Simulation {
  constructor(data,city,net,walking){
    this.data=data; this.city=city; this.net=net; this.walking=walking; this.grid=new TrafficGrid(); this.activeMarks=new Set(); this.elapsed=0; this.frame=0;
    this.paused=false; this.density='city';this.weather='clear'; this.mode='manual';this.actors=[];
    this.seed=8421;this.nextId=1;this.events=[];this.policies=new Map();this.generation=0;
    this.solids=new Map();
    for(const b of data.buildings) {
      let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity;
      for(const [x,z] of b.p){left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,z);bottom=Math.max(bottom,z);}
      for(let x=Math.floor(left/80);x<=right/80;x++) for(let z=Math.floor(top/80);z<=bottom/80;z++){
        const k=x+','+z;if(!this.solids.has(k)) this.solids.set(k,[]);this.solids.get(k).push(b);
      }
    }
    this.waters=data.areas.filter(a=>a.kind==='water').map(a=>{
      const xs=a.p.map(p=>p[0]), zs=a.p.map(p=>p[1]);
      return {...a,minX:Math.min(...xs),maxX:Math.max(...xs),minZ:Math.min(...zs),maxZ:Math.max(...zs)};
    });
    this.reset('burnside','beaverton');
  }
  random(){this.seed=(1664525*this.seed+1013904223)>>>0;return this.seed/4294967296;}
  event(message){this.events.unshift({time:this.elapsed,message});this.events.length=Math.min(12,this.events.length);}
  reset(origin,destination){
    this.origin=locations.find(p=>p.id===origin);
    this.destination=locations.find(p=>p.id===destination);
    const start=this.net.spawn(this.origin);
    this.ego={...start,y:this.city.roadElevation(start.edge.road,start.x,start.z),speed:0,steer:0,throttle:0,brake:0,gear:'D',indicator:'off',odometer:0,collisions:0};
    this.actions=neutral();this.actors=[];this.policies.clear();this.elapsed=0;this.frame=0;this.seed=8421;this.cooldown=0;this.generation++;this.events=[];this.nextId=1;
    this.sources=null;this.feedAt=0;this.trafficUpdate();this.setDestination(destination);this.event('Driving session started');
  }
  setDestination(id){
    this.destination=locations.find(p=>p.id===id);
    const end=this.net.spawn(this.destination);
    const e=this.ego.edge;
    if(e===end.edge && this.ego.t<=end.t){
      this.route=[e];this.reachable=true;
    }else{
      const middle=this.net.route(e.b,end.edge.a);
      this.reachable=middle.length>0||e.b===end.edge.a;
      this.route=this.reachable?[e,...middle,end.edge]:[];
    }
    this.goal=end;this.arrived=false;this.routeIndex=0;this.routeAt=this.elapsed;
  }
  setGear(gear){if(Math.abs(this.ego.speed)<0.8 && ['P','R','N','D'].includes(gear)) this.ego.gear=gear;}
  setMode(mode){this.mode=mode;this.actions=neutral();if(mode==='agent')this.actions.brake=1;}
  command(c) {
    if(c.gear) this.setGear(c.gear);
    this.actions={throttle:clamp(c.throttle??0,0,1),brake:clamp(c.brake??0,0,1),steer:clamp(c.steer??0,-1,1),indicator:c.indicator||'off'};
    this.commandUntil=performance.now()+clamp(c.holdMs??800,100,2000);
  }
  nearRoad(x,z) {
    const e=this.ego;
    return this.net.nearest(x,z,undefined,s=>Math.min(30,Math.abs(this.city.roadElevation(s.road,x,z)-e.y)*1.6)+(1-Math.cos(s.yaw-e.yaw))*0.85);
  }
  wheelsOnRoad(x,z,yaw,edge){
    const ux=Math.sin(yaw),uz=Math.cos(yaw);
    let nearby;
    for(const axle of [-1.38,1.42])for(const side of [-.84,.84]){
      const wx=x+axle*ux-side*uz,wz=z+axle*uz+side*ux;
      if(onCarriageway(edge,wx,wz))continue;
      nearby??=this.net.nearby(x,z).filter(e=>e!==edge&&
        Math.abs(this.city.roadElevation(e.road,x,z)-this.ego.y)<1.8);
      if(!nearby.some(e=>onCarriageway(e,wx,wz)))return false;
    }
    return true;
  }
  obstacle(x,z,e,dist) {
    for(const b of this.solids.get(cell(x,z))||[]) if(!e.road.tunnel && inside(x,z,b.p) && !b.holes?.some(h=>inside(x,z,h))) return true;
    if(!(e.road.bridge && dist<roadWidth(e.road)/2+1)){
      for(const w of this.waters) if(x>=w.minX&&x<=w.maxX&&z>=w.minZ&&z<=w.maxZ&&inside(x,z,w.p)&&!w.holes?.some(h=>inside(x,z,h))) return true;
    }
    return false;
  }
  step(dt) {
    if(this.paused)return;
    this.elapsed+=dt;this.frame++;this.cooldown=Math.max(0,this.cooldown-dt);
    const e=this.ego;
    if(this.mode==='agent'&&performance.now()>(this.commandUntil||0)) this.actions={...neutral(),brake:1};
    const c=this.actions;e.steer=move(e.steer,c.steer,dt*2.4);e.throttle=c.throttle;e.brake=c.brake;e.indicator=c.indicator;
    const wet=this.weather==='rain',dir=e.gear==='R'?-1:1;
    const drive=['R','D'].includes(e.gear)?e.throttle*(e.gear==='R'?2.3:4.8)*Math.max(.18,1-Math.abs(e.speed)/54):0;
    const drag=(e.gear==='N'?.08:.92*(1-e.throttle))+.0024*e.speed**2+(e.brake*(wet?6.1:8.5));
    e.speed=e.gear==='P'?0:clamp(move(e.speed,0,drag*dt)+dir*drive*(1-e.brake)*dt,-8,52);
    if(Math.abs(e.speed)>.1 && e.gear!=='P' && c.brake<.9){
      const dx=Math.sin(e.yaw)*1.5,dz=Math.cos(e.yaw)*1.5;
      const slope=(this.city.roadElevation(e.edge.road,e.x+dx,e.z+dz)-this.city.roadElevation(e.edge.road,e.x-dx,e.z-dz))/3;
      e.speed-=9.81*Math.sin(Math.atan(clamp(slope,-.3,.3)))*dt;
    }
    const yaw=e.yaw-e.speed/2.875*Math.tan(e.steer*(.57/(1+.022*Math.abs(e.speed))))*dt;
    const x=e.x+Math.sin(yaw)*e.speed*dt,z=e.z+Math.cos(yaw)*e.speed*dt;
    if(Math.abs(e.speed)>.005){
      const hit=this.nearRoad(x,z);
      const nose=Math.sign(e.speed)*2.1;
      const nx=x+Math.sin(yaw)*nose,nz=z+Math.cos(yaw)*nose;
      const blocked=!hit || !this.wheelsOnRoad(x,z,yaw,hit.e) || this.obstacle(nx,nz,hit.e,hit.dist) || this.actors.some(a=>{
        if(Math.abs(a.y-e.y)>2.8)return false;
        const dx=a.x-x,dz=a.z-z,along=dx*Math.sin(yaw)+dz*Math.cos(yaw),across=dx*Math.cos(yaw)-dz*Math.sin(yaw);
        return along*Math.sign(e.speed)>-.3 && Math.abs(along)<2.1+halfLength[a.kind]*Math.abs(Math.cos(a.yaw-yaw))+.45 && Math.abs(across)<(a.kind==='pedestrian'||a.kind==='bike'?1.1:1.8);
      });
      if(blocked){
        if(this.cooldown===0){e.collisions++;this.event('Contact · vehicle stopped');this.cooldown=2;}
        e.speed=0;
      }else{
        const old=e.edge;e.odometer+=Math.abs(e.speed)*dt;e.x=x;e.z=z;e.yaw=yaw;e.edge=hit.e;e.t=hit.t;
        e.y=this.city.roadElevation(e.edge.road,x,z);
        if(old!==e.edge) {
          const i=this.route.indexOf(e.edge,this.routeIndex);
          if(i>=0)this.routeIndex=i;
          else if(this.elapsed-this.routeAt>3)this.setDestination(this.destination.id);
        }
        if(!this.arrived && Math.hypot(x-this.goal.x,z-this.goal.z)<18){this.arrived=true;this.event('Destination reached');}
      }
    }
    if(this.frame%24===1)this.trafficUpdate();
    this.grid.update(this);
    for(const m of this.activeMarks){m.waiting=0;m.occupied=0;}
    this.activeMarks.clear();
    for(const actor of this.actors){
      for(const m of actor.walk?.marks||[]){
        if(actor.waiting)m.waiting++;else m.occupied++;
        this.activeMarks.add(m);
      }
    }
    for(const actor of this.actors)this.advanceActor(actor,dt);
  }
  remaining(){
    if(this.arrived)return 0;
    const length=this.route.slice(this.routeIndex).reduce((s,e,i)=>s+e.length*(i===0?1-this.ego.t:1),0);
    return Math.max(0,length-(1-this.goal.t)*this.goal.edge.length);
  }
  nextTurn(){
    if(this.arrived || !this.reachable)return null;
    let distance=this.ego.edge.length*(1-this.ego.t);
    for(let i=this.routeIndex+1;i<this.route.length;i++){
      const prev=this.route[i-1],edge=this.route[i],angle=wrap(edge.yaw-prev.yaw);
      if(Math.abs(angle)>.46 && edge.road!==prev.road && edge.road.name!==prev.road.name){
        return {distance,side:angle<0?'right':'left',street:edge.road.name};
      }
      distance+=edge.length;
    }
    return {distance:this.remaining(),side:'arrive',street:this.destination.label};
  }
  trafficUpdate(){populate(this);}
  neighbors(x,z){return this.grid.near(x,z);}
  // Policies can be async. Slow or disconnected policies fall back to lane following.
  setActorPolicy(id,policy){if(typeof policy==='function')this.policies.set(id,policy);else this.policies.delete(id);}
  actorState(a){return {id:a.id,kind:a.kind,speed:a.speed,street:a.edge?.road.name||a.walk?.road?.name||'',signal:a.edge?signalState(a.edge,this.elapsed):a.waiting?'wait':'walk',intent:a.intent?.turn||'straight'};}
  applyIntent(a,intent){
    if(!a||!intent)return;
    if(a.plan && intent.turn && intent.turn!==a.intent?.turn){a.plan.length=0;a.decisionAt=0;}
    a.intent={pace:clamp(Number.isFinite(intent.pace)?intent.pace:1,0,1.35),turn:['left','right','straight'].includes(intent.turn)?intent.turn:null,until:this.elapsed+clamp(Number.isFinite(intent.seconds)?intent.seconds:4,.2,15)};
  }
  advanceActor(a,dt){
    if(a.intent && a.intent.until<this.elapsed)a.intent=null;
    const policy=this.policies.get(a.id);
    if(policy&&!a.pending && this.elapsed>=(a.askAt||0)){
      a.pending=true; a.askAt=this.elapsed+1;
      Promise.resolve().then(()=>policy(this.actorState(a))).then(r=>this.applyIntent(a,r)).catch(()=>{}).finally(()=>a.pending=false);
    }
    if(a.kind==='pedestrian')this.walking.advance(a,dt,this);
    else drive(this,a,dt);
  }
}
