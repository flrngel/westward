import {routeChoices,itinerary,nextManeuver} from './navigation.js';
import {SafetyLog,riderId} from './safety-log.js';
import {rememberPose,pedestrianContacts,updateInjuredPedestrian} from './pedestrian-contact.js';
import {updateRack,groundMotion} from './steering.js';
import {recoveryPose} from './road-recovery.js';
import { DrivingSurfaces } from './driving-surfaces.js';
import { signalState } from './traffic-signals.js';
import {trafficImpactSpeed} from './vehicle-contact.js';
import { TrafficGrid, populate, drive } from './traffic.js';
import { DEFAULT_DENSITY } from './traffic-presets.js';
import { clamp, locations } from './road-utils.js';

const move = (a,b,d)=>a+clamp(b-a,-d,d);
const neutral = ()=>({steer:0,throttle:0,brake:0,indicator:'off'});
export class Simulation {
  constructor(data,city,net,walking,{ephemeral=false,roadAnchor=null}={}){
    this.data=data; this.city=city; this.net=net; this.walking=walking; this.grid=new TrafficGrid(); this.activeMarks=new Set(); this.elapsed=0; this.frame=0;
    this.paused=false; this.density=DEFAULT_DENSITY;this.weather='clear'; this.mode='manual';this.actors=[];
    this.signalOffset=0;this.population=null;this.seed=8421;this.nextId=1;this.events=[];this.policies=new Map();this.generation=0;
    this.safety=new SafetyLog(ephemeral);
    this.surfaces=new DrivingSurfaces(data,city,net);
    const start=roadAnchor&&recoveryPose(this,roadAnchor);
    this.reset('burnside','nike',8421,start?{start}:undefined);
  }
  random(){this.seed=(1664525*this.seed+1013904223)>>>0;return this.seed/4294967296;}
  event(message){this.events.unshift({time:this.elapsed,message});this.events.length=Math.min(12,this.events.length);}
  reset(origin,destination,seed=this.initialSeed??8421,trip){
    this.origin=locations.find(p=>p.id===origin);
    this.destination=this.resolveDestination(destination);
    this.safety.begin(this);
    const start=trip?.start??this.net.spawn(this.origin);
    this.ego={...start,y:this.city.roadElevation(start.edge.road,start.x,start.z),speed:0,steer:0,throttle:0,brake:0,gear:'D',indicator:'off',odometer:0,collisions:0,
      wheelDeg:0,roadWheel:0,yawRate:0,sideSpeed:0,motion:'road',vy:0,pitch:0,roll:0,rollRate:0,damage:0};
    this.surfaces.fitVehicle(this.ego,'ego');
    this.pendingGear=null;this.splash=null;this.failure=null;this.fall=null;this.inContact=false;this.railGaps=[];this.commandUntil=0;
    this.actions=neutral();this.actors=[];this.policies.clear();this.elapsed=0;this.frame=0;this.initialSeed=seed;this.seed=seed;this.cooldown=0;this.generation++;this.events=[];this.nextId=1;
    this.sources=null;this.feedAt=0;for(const m of this.activeMarks){m.waiting=0;m.occupied=0;}this.activeMarks.clear();
    this.trafficUpdate();
    if(trip?.start){
      this.safety.current.startPosition={x:start.x,y:this.ego.y,z:start.z,wayId:start.edge.road.wayId};
      this.safety.checkpoint(0,0);
    }
    if(trip?.choices){
      this.goal=trip.goal;this.choices=trip.choices;this.arrived=false;this.selectRoute(trip.index);
    }else this.setDestination(destination);
    this.event('Driving session started');
  }
  resolveDestination(value){
    if(typeof value==='object')return value;
    return locations.find(p=>p.id===value)||(this.destination?.id===value?this.destination:null);
  }
  setDestination(value){
    this.destination=this.resolveDestination(value);
    this.safety.current.destination=this.destination.id;
    this.goal=this.destination.target||this.net.spawn(this.destination);
    this.arrived=false;
    this.planRoutes();
  }
  planRoutes(preserve=false){
    let keep=null;
    if(preserve&&this.reachable&&this.route[this.routeIndex]===this.ego.edge&&!this.arrived)
      keep=itinerary(this.route.slice(this.routeIndex),this.ego.t,this.goal.t);
    this.choices=routeChoices(this.net,this.ego,this.goal,keep);
    this.selectRoute(0);
  }
  selectRoute(index){
    const choice=this.choices[index],at=choice?.edges.indexOf(this.ego.edge)??-1;
    if(choice&&at<0){this.planRoutes();return;}
    this.selectedRoute=index;this.route=choice?.edges||[];this.reachable=Boolean(choice);
    this.routeIndex=Math.max(0,at);this.routeAt=this.elapsed;this.offRouteSince=null;
    this.routeRevision=(this.routeRevision||0)+1;
  }
  recoverVehicle(){
    const e=this.ego;
    if(this.lockstep||this.mode!=='manual'||this.disabled||e.motion==='airborne'||Math.abs(e.speed)>.3)return false;
    const spot=recoveryPose(this,e,3);
    if(!spot)return false;
    const from={x:e.x,y:e.y,z:e.z};
    Object.assign(e,{x:spot.x,z:spot.z,yaw:spot.yaw,speed:0,gear:'D',wheelDeg:0,roadWheel:0,steer:0,
      pitch:0,roll:0,yawRate:0,sideSpeed:0,throttle:0,brake:0,indicator:'off'});
    this.setSupport({kind:'road',edge:spot.edge,t:spot.t,y:spot.y});
    this.surfaces.fitVehicle(e,'ego');
    this.pendingGear=null;this.inContact=false;this.actions=neutral();this.planRoutes();
    this.safety.recovery(this,from,{x:e.x,y:e.y,z:e.z});this.event('Vehicle returned to road');
    return true;
  }
  get signalTime(){return this.elapsed+this.signalOffset;}
  get disabled(){return this.ego.motion==='sinking'||this.ego.motion==='wrecked';}
  setGear(gear){
    const e=this.ego;
    if(this.disabled||e.motion==='airborne'||!['P','R','N','D'].includes(gear))return false;
    if(gear===e.gear){this.pendingGear=null;return true;}
    if(gear==='R'||gear==='D'){
      if(Math.abs(e.speed)>.06){this.pendingGear=gear;return true;}
      e.speed=e.sideSpeed=e.yawRate=0;
    }else if(Math.abs(e.speed)>=.8)return false;
    this.pendingGear=null;e.gear=gear;return true;
  }
  setMode(mode){this.mode=mode;this.pendingGear=null;this.actions=neutral();if(mode==='agent')this.actions.brake=1;}
  command(c) {
    if(this.disabled)throw Error('Vehicle disabled. Restart the drive.');
    if(c.gear) this.setGear(c.gear);
    this.actions={throttle:clamp(c.throttle??0,0,1),brake:clamp(c.brake??0,0,1),steer:clamp(c.steer??0,-1,1),indicator:c.indicator||'off'};
    this.commandUntil=performance.now()+clamp(c.holdMs??800,100,2000);
  }
  finish(reason){
    if(this.failure)return;
    const e=this.ego;
    this.failure={reason,at:this.elapsed};this.pendingGear=null;
    e.motion='wrecked';e.damage=1;e.speed=e.vy=e.throttle=e.yawRate=e.sideSpeed=0;e.brake=1;
    this.actions=neutral();this.event(reason);
  }
  impact(speed,reason,stop=true){
    const e=this.ego;
    if(!this.inContact && this.cooldown===0){
      e.collisions++;e.damage=clamp(e.damage+(Math.max(0,speed-3)/15)**2,0,1);
      this.cooldown=.65;this.event('Vehicle impact');
    }
    this.inContact=true;if(stop)e.speed=e.yawRate=e.sideSpeed=0;
    if(e.damage>=1||speed>=18)this.finish(reason);
  }
  enterWater(surface){
    const e=this.ego;
    this.splash={x:e.x,y:surface.y,z:e.z,name:surface.name,at:this.elapsed,
      strength:clamp((Math.abs(e.vy)+Math.abs(e.speed)*.3)/16,.35,1.5)};
    e.motion='sinking';e.vy=0;e.y=surface.y;e.throttle=0;e.speed*=.4;
    this.event('Water entry');
  }
  setSupport(surface){
    const e=this.ego,wasOff=e.motion!=='road',oldEdge=e.edge;
    e.y=surface.y;e.motion=surface.kind;e.vy=0;e.rollRate=0;this.fall=null;
    if(!surface.edge)return;
    e.edge=surface.edge;e.t=surface.t;
    if(this.arrived)return;
    if(wasOff||oldEdge!==e.edge||this.offRouteSince!=null||!this.reachable){
      const index=this.route.indexOf(e.edge,this.routeIndex);
      if(index>=0){this.routeIndex=index;this.offRouteSince=null;}
      else{
        this.offRouteSince??=this.elapsed;
        if(wasOff||(this.elapsed-this.offRouteSince>.75&&this.elapsed-this.routeAt>(this.reachable?1.5:8)))this.planRoutes();
      }
    }
    if(e.edge.segment===this.goal.edge.segment&&Math.hypot(e.x-this.goal.x,e.z-this.goal.z)<10){
      this.arrived=true;this.event('Destination reached');
    }
  }
  airborne(dt){
    const e=this.ego,oldY=e.y;
    e.x+=e.flightVx*dt;e.z+=e.flightVz*dt;e.yaw-=e.yawRate*dt;
    e.odometer+=Math.abs(e.speed)*dt;e.vy-=9.81*dt;e.y+=e.vy*dt;
    e.roll+=e.rollRate*dt;e.pitch=Math.min(1.05,e.pitch+.32*dt);
    const surface=this.surfaces.support(e.x,e.z,oldY+.05,e.yaw,e.edge,true);
    if(this.surfaces.buildingAt(e.x,e.y,e.z)){this.finish('Vehicle wrecked on impact');return;}
    if(e.y>surface.y)return;
    if(surface.kind==='water'){this.enterWater(surface);return;}
    const dropSpeed=-e.vy;
    this.setSupport(surface);
    if(dropSpeed>10)this.finish('Vehicle wrecked on landing');
    else{e.damage=clamp(e.damage+Math.max(0,dropSpeed-4)*.07,0,1);e.speed*=.8;if(e.damage>=1)this.finish('Vehicle wrecked on landing');}
  }
  driveVehicle(dt){
    const e=this.ego;
    if(e.motion==='wrecked')return;
    if(e.motion==='sinking'){
      const age=this.elapsed-this.splash.at;
      e.speed*=Math.exp(-2.9*dt);
      e.x+=Math.sin(e.yaw)*e.speed*dt;e.z+=Math.cos(e.yaw)*e.speed*dt;
      e.y=this.splash.y-1.45*age;e.pitch=move(e.pitch,.34,dt*.6);e.roll=move(e.roll,.16,dt*.55);
      if(age>=1.55)this.finish('Vehicle submerged');
      return;
    }
    if(e.motion==='airborne'){this.airborne(dt);return;}
    if(this.mode==='agent'&&!this.lockstep&&performance.now()>(this.commandUntil||0)){this.actions={...neutral(),brake:1};this.pendingGear=null;}
    if(this.pendingGear&&Math.abs(e.speed)<=.06)this.setGear(this.pendingGear);
    // An opposite-direction request first brings the vehicle to a stop.
    const c=this.pendingGear?{...this.actions,throttle:0,brake:1}:this.actions,wet=this.weather==='rain',rough=e.motion==='offroad';
    updateRack(e,c,dt);e.throttle=c.throttle;e.brake=c.brake;e.indicator=c.indicator;
    const slope=-Math.tan(e.pitch);
    const grip=rough?(wet?.48:.65):1,dir=e.gear==='R'?-1:1;
    const motor=e.gear==='R'?4.8*Math.max(0,1-Math.max(0,-e.speed)/8):4.8*Math.max(.18,1-Math.abs(e.speed)/54);
    const drive=['R','D'].includes(e.gear)?e.throttle*motor*grip:0;
    const drag=(e.gear==='N'?.08:.92*(1-e.throttle))+.0024*e.speed**2+e.brake*(wet?6.1:8.5)*grip+(rough?.55+Math.abs(e.speed)*.13:0);
    e.speed=e.gear==='P'?0:clamp(move(e.speed,0,drag*dt)+dir*drive*(1-e.brake)*dt,-8,52);
    if(Math.abs(e.speed)>.1&&c.brake<.9)e.speed-=9.81*Math.sin(Math.atan(clamp(slope,-.6,.6)))*dt;
    if(Math.abs(e.speed)<.005){e.yawRate=e.sideSpeed=0;return;}
    const next=groundMotion(e,dt,grip*(wet?.68:.96));
    const rail=this.surfaces.railContact(e,next,this.railGaps,dt);
    const sliding=rail&&rail.normalSpeed<3.8;
    if(sliding){
      // Keep the rolling component along the rail, even when the old pose
      // already straddled it. Do not turn depenetration into speed or mileage.
      next.x-=(rail.depth+.00001)*rail.nx;
      next.z-=(rail.depth+.00001)*rail.nz;
      const tangent=Math.abs(Math.sin(next.yaw)*rail.nz-Math.cos(next.yaw)*rail.nx);
      if(rail.normalSpeed>.001)e.speed*=tangent;
    }
    const {x,z,yaw}=next;
    if(!this.surfaces.inBounds(x,z)){e.speed=0;return;}
    const tunnel=e.motion==='road'&&e.edge.road.tunnel;
    if(this.surfaces.tunnelWallContact(e,next)||
       (!tunnel&&(this.surfaces.buildingContact(e,next)||this.city.treeContact?.(e,next)))){
      this.impact(Math.abs(e.speed),'Vehicle wrecked on impact');return;
    }
    for(const actor of this.actors){
      const closing=trafficImpactSpeed(e,next,actor,dt);
      if(closing!==null){this.impact(closing,'Vehicle wrecked in a collision');return;}
    }
    if(sliding){
      this.impact(rail.normalSpeed,'Vehicle wrecked on impact',false);
      if(this.disabled)return;
    }else if(rail){
      this.railGaps=[...this.railGaps,rail];e.speed*=.78;e.damage=Math.min(.9,e.damage+.12);
      this.event('Bridge railing gave way');
    }
    const surface=this.surfaces.groundSupport(e,next);
    const oldY=e.y;this.inContact=Boolean(sliding);
    e.odometer+=sliding?Math.abs(e.speed)*dt:Math.hypot(x-e.x,z-e.z);e.x=x;e.z=z;e.yaw=yaw;e.yawRate=next.yawRate;e.sideSpeed=next.sideSpeed;
    if(oldY-surface.y>.55){
      this.fall={from:oldY};e.flightVx=Math.sin(yaw)*e.speed-Math.cos(yaw)*e.sideSpeed;
      e.flightVz=Math.cos(yaw)*e.speed+Math.sin(yaw)*e.sideSpeed;e.motion='airborne';e.vy=clamp(e.speed*slope,-4,4);e.throttle=e.brake=0;
      const lateral=Math.sin(yaw)*e.edge.uz-Math.cos(yaw)*e.edge.ux;
      e.rollRate=clamp(lateral*e.speed*.085,-.85,.85);this.event('Vehicle airborne');return;
    }
    if(surface.kind==='water'){this.enterWater(surface);return;}
    this.setSupport(surface);
  }
  step(dt){
    if(this.paused)return;
    rememberPose(this.ego);
    for(const actor of this.actors)rememberPose(actor);
    this.elapsed+=dt;this.frame++;this.cooldown=Math.max(0,this.cooldown-dt);
    const previousRoll=this.ego.roll,previousMotion=this.ego.motion;
    this.driveVehicle(dt);
    if(this.ego.motion==='road'||this.ego.motion==='offroad'){
      this.surfaces.fitVehicle(this.ego,'ego');
      if((previousMotion==='road'||previousMotion==='offroad')&&dt>0){
        this.ego.rollRate=(this.ego.roll-previousRoll)/dt;
        this.ego.vy=(this.ego.y-this.ego.before.y)/dt;
      }
    }
    if(this.frame%24===1)this.trafficUpdate();
    this.grid.update(this);
    for(const m of this.activeMarks){m.waiting=0;m.occupied=0;}
    this.activeMarks.clear();
    for(const actor of this.actors){
      for(const m of actor.walk?.marks||[]){
        if(actor.injury?.body)continue;
        if(actor.waiting)m.waiting++;else m.occupied++;
        this.activeMarks.add(m);
      }
    }
    for(const actor of this.actors)this.advanceActor(actor,dt);
    pedestrianContacts(this,dt);
  }
  remaining(){
    if(this.arrived||!this.reachable)return 0;
    return Math.max(0,this.choices[this.selectedRoute].lengths[this.routeIndex]-this.ego.t*this.ego.edge.length);
  }
  remainingSeconds(){
    if(this.arrived||!this.reachable)return 0;
    return Math.max(0,this.choices[this.selectedRoute].times[this.routeIndex]-this.ego.t*this.ego.edge.seconds);
  }
  nextTurn(){return nextManeuver(this);}
  trafficUpdate(){populate(this);}
  neighbors(x,z,radius){return this.grid.near(x,z,radius);}
  // Policies can be async. Slow or disconnected policies fall back to lane following.
  setActorPolicy(id,policy){if(typeof policy==='function')this.policies.set(id,policy);else this.policies.delete(id);}
  actorState(a){
    const injury=a.injury,cyclist=a.kind==='bike';
    const condition=cyclist?(injury?.body?'dismounted':'riding'):a.kind==='pedestrian'?(injury?.outcome??'walking'):undefined;
    const state={id:a.id,kind:a.kind,condition,speed:a.speed,street:a.edge?.road.name||a.walk?.road?.name||'',
      signal:a.edge?signalState(a.edge,this.signalTime):a.waiting?'wait':'walk',intent:a.intent?.turn||'straight'};
    if(injury?.body){
      const {body,bicycle}=injury;
      state.person={id:cyclist?riderId(a):a.id,outcome:injury.outcome,resting:body.sleeping,
        joints:Object.fromEntries(Object.entries(body.points).map(([name,n])=>[name,n.p.toArray()]))};
      if(bicycle)state.bicycle={id:a.id,resting:bicycle.sleeping,frontHub:bicycle.points.frontHub.p.toArray(),
        rearHub:bicycle.points.rearHub.p.toArray(),rightGrip:bicycle.points.rightGrip.p.toArray()};
    }
    return state;
  }
  applyIntent(a,intent){
    if(!a||!intent||a.injury)return;
    if(a.plan && intent.turn && intent.turn!==a.intent?.turn){a.plan.length=0;a.decisionAt=0;}
    a.intent={pace:clamp(Number.isFinite(intent.pace)?intent.pace:1,0,1.35),turn:['left','right','straight'].includes(intent.turn)?intent.turn:null,until:this.elapsed+clamp(Number.isFinite(intent.seconds)?intent.seconds:4,.2,15)};
  }
  advanceActor(a,dt){
    if(a.injury){
      if(a.kind!=='bike'||a.injury.body){updateInjuredPedestrian(a,this,dt);return;}
      if(this.elapsed-a.injury.at>.95)a.injury=null;
    }
    if(a.intent && a.intent.until<this.elapsed)a.intent=null;
    const policy=this.policies.get(a.id);
    if(policy&&!a.pending && this.elapsed>=(a.askAt||0)){
      a.pending=true; a.askAt=this.elapsed+1;
      Promise.resolve().then(()=>policy(this.actorState(a))).then(r=>this.applyIntent(a,r)).catch(()=>{}).finally(()=>a.pending=false);
    }
    if(a.kind==='pedestrian')this.walking.advance(a,dt,this);
    else{
      drive(this,a,dt);
      this.surfaces.fitVehicle(a,a.kind);
    }
  }
}
