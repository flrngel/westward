import { Network, signalState } from './network.js';
import { clamp, laneOffset, locations, pointAt, project, roadWidth, speedLimit, MPH } from './road-utils.js';

const wrap = a=>Math.atan2(Math.sin(a),Math.cos(a));
const move = (a,b,d)=>a+clamp(b-a,-d,d);
const cell=(x,z)=>Math.floor(x/80)+','+Math.floor(z/80);
const neutral = ()=>({steer:0,throttle:0,brake:0,indicator:'off'});
const palette=[0xddded4,0x38566a,0xb4493a,0xa8b5ad,0x857765,0x35564f,0xceac70,0x535866];
const sizes={bus:6,van:2.8,car:2.2,bike:0.9,pedestrian:0.35};
function inside(x,z,p) {
  let result=false;
  for(let i=0,j=p.length-1;i<p.length;j=i++) {
    const [a,b]=p[i],[c,d]=p[j];
    if((b>z)!==(d>z) && x<(c-a)*(z-b)/(d-b)+a) result=!result;
  }
  return result;
}
export class Simulation {
  constructor(data,city){
    this.data=data; this.city=city; this.net=new Network(data); this.elapsed=0; this.frame=0;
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
    this.lastTraffic=[Infinity,Infinity];this.trafficUpdate();this.setDestination(destination);this.event('Driving session started');
  }
  setDestination(id){
    this.destination=locations.find(p=>p.id===id);
    const end=this.net.spawn(this.destination);
    const e=this.ego.edge;
    this.route=this.net.route(e.b,end.edge.a);
    this.reachable=this.route.length>0||e.b===end.edge.a;
    if(this.reachable)this.route=[e,...this.route,end.edge];
    this.routeLength=this.route.reduce((sum,s)=>sum+s.length,0);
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
  obstacle(x,z,e,dist) {
    for(const b of this.solids.get(cell(x,z))||[]) if(!e.road.tunnel && inside(x,z,b.p)) return true;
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
    const yaw=e.yaw-e.speed/2.875*Math.tan(e.steer*(.57/(1+.022*Math.abs(e.speed))))*dt;
    const x=e.x+Math.sin(yaw)*e.speed*dt,z=e.z+Math.cos(yaw)*e.speed*dt;
    if(Math.abs(e.speed)>.005){
      const hit=this.nearRoad(x,z);
      const nose=Math.sign(e.speed)*2.1;
      const nx=x+Math.sin(yaw)*nose,nz=z+Math.cos(yaw)*nose;
      const blocked=!hit || hit.dist>roadWidth(hit.e.road)/2+8 || this.obstacle(nx,nz,hit.e,hit.dist) || this.actors.some(a=>{
        if(Math.abs(a.y-e.y)>2.8)return false;
        const dx=a.x-x,dz=a.z-z,along=dx*Math.sin(yaw)+dz*Math.cos(yaw),across=dx*Math.cos(yaw)-dz*Math.sin(yaw);
        return along*Math.sign(e.speed)>-.3 && Math.abs(along)<2.1+sizes[a.kind]*Math.abs(Math.cos(a.yaw-yaw))+.45 && Math.abs(across)<(a.kind==='pedestrian'||a.kind==='bike'?1.1:1.8);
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
    for(const actor of this.actors)this.advanceActor(actor,dt);
  }
  remaining(){
    if(this.arrived)return 0;
    return this.route.slice(this.routeIndex).reduce((s,e,i)=>s+e.length*(i===0?1-this.ego.t:1),0);
  }
  trafficUpdate(){
    const {x,z}=this.ego;
    const target={quiet:15,city:36,rush:62}[this.density];
    this.actors=this.actors.filter(a=>Math.hypot(a.x-x,a.z-z)<340).slice(0,target);
    for(const id of this.policies.keys())if(!this.actors.some(a=>a.id===id))this.policies.delete(id);
    if(this.actors.length>=target)return;
    const nearby=this.net.nearby(x,z,2).filter(e=>e.length>7 && e.road.kind!=='service' && project(e,x,z).dist<200);
    if(!nearby.length)return;
    for(let tries=0;tries<target*4&&this.actors.length<target;tries++){
      const e=nearby[Math.floor(this.random()*nearby.length)], t=.1+this.random()*.8, roll=this.random();
      const fast=/motorway|trunk/.test(e.road.kind);
      const kind=roll<.20&&!fast?'pedestrian':roll<.27&&!fast?'bike':roll<.31?'bus':roll<.43?'van':'car';
      const isCross=kind==='pedestrian' && this.random()<.35 && e.b.in.length>=2;
      const offset=kind==='pedestrian'?roadWidth(e.road)/2+1:kind==='bike'?roadWidth(e.road)/2-.55:laneOffset(e);
      const [px,pz]=pointAt(e,isCross?1:t,offset);
      if(Math.hypot(px-x,pz-z)<13||this.actors.some(a=>Math.hypot(a.x-px,a.z-pz)<7))continue;
      const desired=kind==='pedestrian'?1+this.random()*.6:kind==='bike'?3+this.random()*2:Math.min(speedLimit(e.road)/MPH,16)*(.60+this.random()*.32);
      const a={id:'npc-'+this.nextId++,kind,color:palette[Math.floor(this.random()*palette.length)],edge:e,t:isCross?1:t,x:px,z:pz,y:this.city.roadElevation(e.road,px,pz),yaw:e.yaw,speed:desired,desired,offset,brake:0,indicator:'off',cross:isCross,crossDir:1,intent:null};
      this.actors.push(a);
    }
  }
  // Policies can be async. Slow or disconnected policies fall back to lane following.
  setActorPolicy(id,policy){if(typeof policy==='function')this.policies.set(id,policy);else this.policies.delete(id);}
  actorState(a){return {id:a.id,kind:a.kind,speed:a.speed,street:a.edge.road.name,signal:signalState(a.edge,this.elapsed),intent:a.intent?.turn||'straight'};}
  applyIntent(a,intent){
    if(!a||!intent)return;
    a.intent={pace:clamp(Number.isFinite(intent.pace)?intent.pace:1,0,1.35),turn:['left','right','straight'].includes(intent.turn)?intent.turn:null,until:this.elapsed+clamp(Number.isFinite(intent.seconds)?intent.seconds:4,.2,15)};
  }
  advanceActor(a,dt){
    const e=a.edge;
    if(a.intent && a.intent.until<this.elapsed)a.intent=null;
    const policy=this.policies.get(a.id);
    if(policy&&!a.pending && this.elapsed>=(a.askAt||0)){
      a.pending=true; a.askAt=this.elapsed+1;
      Promise.resolve().then(()=>policy(this.actorState(a))).then(r=>this.applyIntent(a,r)).catch(()=>{}).finally(()=>a.pending=false);
    }
    let desired=a.desired*(a.intent?.pace??1);
    if(a.cross){
      const width=roadWidth(e.road)/2+1;
      const state=signalState(e,this.elapsed);
      if(Math.abs(a.offset)>width-.15 && e.b.signal && state!=='red')desired=0;
      a.speed=desired;a.offset-=a.crossDir*desired*dt;
      if(Math.abs(a.offset)>width){a.offset=clamp(a.offset,-width,width);a.crossDir*=-1;}
      const [x,z]=pointAt(e,1,a.offset);a.x=x;a.z=z;a.yaw=e.yaw+a.crossDir*Math.PI/2;
    }else{
      const ped=a.kind==='pedestrian',gap=(1-a.t)*e.length;
      if(!ped){
        if(signalState(e,this.elapsed)!=='green' && gap<Math.max(6,a.speed*a.speed/7+3))desired=Math.min(desired,Math.max(0,(gap-3)*.8));
        for(const other of [this.ego,...this.actors]){
          if(other===a||Math.abs(other.y-a.y)>3)continue;
          const dx=other.x-a.x,dz=other.z-a.z,front=dx*e.ux+dz*e.uz,side=Math.abs(dx*e.uz-dz*e.ux);
          const length=sizes[a.kind]+(sizes[other.kind]||2.2)+1;
          if(front>0 && front<length+a.speed*1.35 && side<1.9)desired=Math.min(desired,Math.max(0,(front-length)*.8));
          // Yield to conflicting traffic already in an uncontrolled intersection.
          if(!e.b.signal&&gap<10&&gap>2.8&&other.id && other.id<a.id && Math.hypot(other.x-e.b.x,other.z-e.b.z)<6 && Math.abs(Math.sin(other.yaw-e.yaw))>.65)desired=0;
        }
      }
      a.brake=desired<a.speed-.3?1:0;a.speed=move(a.speed,desired,dt*(a.brake?5:1.9));a.t+=a.speed*dt/e.length;
      if(a.t>=1){
        const choices=e.b.out.filter(o=>o.b!==e.a && o.road.kind!=='service' && (!ped||!/motorway|trunk/.test(o.road.kind)));
        const turn=a.intent?.turn;
        const wanted=turn==='right'?-1.57:turn==='left'?1.57:0;
        const ranked=choices.map(o=>({o,s:Math.abs(wrap(o.yaw-e.yaw-wanted))+this.random()*(turn ? 0.2 : 1.7)})).sort((a,b)=>a.s-b.s);
        const next=ranked[0]?.o||e.b.out.find(o=>o.b===e.a);
        if(!next){a.speed=0;a.t=1;return;}
        a.edge=next;a.t=0;a.offset=ped?roadWidth(next.road)/2+1:a.kind==='bike'?roadWidth(next.road)/2-.55:laneOffset(next);
        a.indicator='off';
      } else if(a.intent?.turn&&gap<23)a.indicator=a.intent.turn==='straight'?'off':a.intent.turn;
      const [x,z]=pointAt(a.edge,a.t,a.offset);
      a.x=move(a.x,x,dt*(a.speed+4));a.z=move(a.z,z,dt*(a.speed+4));a.yaw+=clamp(wrap(a.edge.yaw-a.yaw),-dt*3,dt*3);
    }
    a.y=this.city.roadElevation(a.edge.road,a.x,a.z)+(a.kind==='pedestrian'?.12:0);
  }
}
