// Trainer metrics and optional onboard measurements are returned separately.
import {CAMERAS} from './rig.js';
import {locations,speedLimit} from './road-utils.js';
import {routeChoices} from './navigation.js';
import {vehicleSample} from './vehicle-sensors.js';
import {onboardItinerary} from './onboard-itinerary.js';

import {DT,DEFAULT_SCENARIO,spec} from './experiment-spec.js';
export {DT,DEFAULT_SCENARIO};
const ids=CAMERAS.map(c=>c.id);
const places=locations.map(l=>l.id);
const ownKeys=(value,keys)=>value&&typeof value==='object'&&!Array.isArray(value)&&Object.keys(value).every(k=>keys.includes(k));
function member(name,value,choices){
  if(!choices.includes(value))throw Error('Invalid '+name+'. Choose '+choices.join(', ')+'.');
}
function integer(name,value,lo,hi){
  if(!Number.isInteger(value)||value<lo||value>hi)throw Error(name+' must be an integer from '+lo+' to '+hi+'.');
}
export function scenario(input){
  if(!ownKeys(input,Object.keys(DEFAULT_SCENARIO)))throw Error('Unknown scenario option');
  const c={...DEFAULT_SCENARIO,...input};
  integer('Seed',c.seed,0,0xffffffff);integer('Episode limit',c.maxTicks,1,216000);integer('Route index',c.routeIndex,0,2);
  if(typeof c.onboard!=='boolean' && c.onboard!=='navigation')throw Error('onboard must be a boolean or navigation');
  member('origin',c.origin,places);member('destination',c.destination,places);
  if(c.origin===c.destination)throw Error('Choose a different destination.');
  member('weather',c.weather,['clear','rain','dusk']);member('traffic',c.density,spec.density);
  integer('Signal offset',c.signalOffset,0,3600);
  if(c.population!==null){
    if(!ownKeys(c.population,['vehicles','pedestrians','bicycles']))throw Error('Invalid population targets');
    integer('Vehicles',c.population.vehicles,0,180);integer('Pedestrians',c.population.pedestrians,0,60);integer('Bicycles',c.population.bicycles,0,24);
  }
  member('graphics',c.quality,['atlas','studio']);member('camera width',c.width,[160,320,640]);
  if(!Array.isArray(c.cameras)||!c.cameras.length||c.cameras.length>8||new Set(c.cameras).size!==c.cameras.length||
    !c.cameras.every(id=>ids.includes(id)))throw Error('Choose one to eight distinct mounted cameras.');
  return c;
}
function readAction(action){
  if(!ownKeys(action,['throttle','brake','steer','gear','indicator']))throw Error('Unknown action field');
  for(const k of ['steer','throttle','brake']){
    const v=action[k];
    if(!Number.isFinite(v)||v<(k==='steer'?-1:0)||v>1)throw Error('Invalid '+k+' value');
  }
  if(action.gear!==undefined)member('gear',action.gear,['P','N','D','R']);
  if(action.indicator!==undefined)member('indicator',action.indicator,['off','left','right','hazard']);
  return action;
}
const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const yieldBrowser=()=>new Promise(resolve=>setTimeout(resolve,0));

export class Experiment{
  constructor(sim,gfx,onReset){
    this.sim=sim;this.gfx=gfx;this.onReset=onReset;this.busy=false;this.recentResets=new Set();
  }
  release(){
    if(this.busy)throw Error('Wait for the active step to finish.');
    this.config=null;this.last=null;this.snapshot=null;
    this.sim.lockstep=false;this.sim.commandUntil=0;
  }
  async handle(type,message){
    if(!message||!uuid.test(message.requestId))throw Error('A UUID requestId is required');
    const {requestId,...input}=message;
    const signature=JSON.stringify([type,input]);
    if(this.busy)throw Error('Experiment busy');
    if(this.last?.id===requestId){
      if(signature!==this.last.signature)throw Error('requestId reused with different arguments');
      // If rendering failed after physics advanced, repeat only the observation.
      this.busy=true;try{return await this.observeLast();}finally{this.busy=false;}
    }
    this.busy=true;
    try{
      let result;
      if(type==='reset'){
        if(this.recentResets.has(requestId))throw Error('Reset request has been superseded');
        result=this.reset(input);
        this.recentResets.add(requestId);
        if(this.recentResets.size>64)this.recentResets.delete(this.recentResets.values().next().value);
      }else result=await this.advance(input);
      this.last={id:requestId,signature,result};this.snapshot=null;
      return await this.observeLast();
    }finally{this.busy=false;}
  }
  reset(input){
    const c=scenario(input),s=this.sim;
    const start=s.net.spawn(locations.find(l=>l.id===c.origin)),goal=s.net.spawn(locations.find(l=>l.id===c.destination));
    const choices=routeChoices(s.net,start,goal);
    if(!choices[c.routeIndex])throw Error('This trip has '+choices.length+' available routes');
    this.onReset();
    s.weather=c.weather;s.density=c.density;s.population=c.population;s.signalOffset=c.signalOffset;
    s.reset(c.origin,c.destination,c.seed,{start,goal,choices,index:c.routeIndex});
    s.lockstep=true;s.paused=false;s.setMode('agent');this.config=c;this.finished=false;
    this.gfx.configure(c.quality,c.weather);
    this.busPrevious={speed:0,lateral:0};
    const result=this.result(0,0,0);
    if(c.onboard){
      if(c.onboard===true)result.itinerary=onboardItinerary(choices[c.routeIndex],start,s.net);
      result.instruments=[vehicleSample(s.ego,this.busPrevious,0)];
    }
    return result;
  }
  async advance(input){
    if(!ownKeys(input,['episodeId','expectedFrame','ticks','action','intents']))throw Error('Unknown step field');
    const s=this.sim;
    if(!this.config||s.safety.current.episodeId!==input.episodeId||input.expectedFrame!==s.frame)throw Error('Stale episode or frame');
    if(this.finished)throw Error('Episode finished. Reset to start another.');
    const ticks=input.ticks??1;
    integer('Ticks',ticks,1,600);
    const action=readAction(input.action);
    const intents=input.intents??[];
    if(!Array.isArray(intents)||intents.length>64)throw Error('Supply at most 64 NPC intents per step');
    const targets=intents.map(intent=>{
      if(!ownKeys(intent,['id','pace','turn','seconds'])||typeof intent.id!=='string')throw Error('Invalid NPC intent');
      const target=s.actors.find(a=>a.id===intent.id);
      if(!target||target.injury)throw Error('Actor unavailable in this frame');
      if(intent.turn!==undefined)member('turn',intent.turn,['straight','left','right']);
      if(intent.pace!==undefined&&(!Number.isFinite(intent.pace)||intent.pace<0||intent.pace>1.35))throw Error('Invalid NPC pace');
      if(intent.seconds!==undefined&&(!Number.isFinite(intent.seconds)||intent.seconds<.2||intent.seconds>15))throw Error('Invalid intent duration');
      return target;
    });
    intents.forEach((intent,i)=>s.applyIntent(targets[i],intent));
    s.command(action);
    const samples=this.config.onboard?[]:null;
    let progress=0,i=0,deadline=performance.now()+10;
    const beforeCollisions=s.ego.collisions,beforePeople=s.safety.current.counts.contacts;
    for(;i<ticks;){
      const revision=s.routeRevision,remaining=s.remaining(),travel=s.ego.odometer;
      const onRoute=s.ego.motion==='road'&&s.offRouteSince==null;
      s.step(DT);i++;
      if(samples)samples.push(vehicleSample(s.ego,this.busPrevious,DT));
      if(onRoute&&s.ego.motion==='road'&&s.offRouteSince==null&&s.routeRevision===revision){
        const displacement=s.ego.odometer-travel;
        progress+=Math.max(-displacement,Math.min(displacement,remaining-s.remaining()));
      }
      if(s.arrived||s.disabled||s.frame>=this.config.maxTicks)break;
      if(performance.now()>=deadline){await yieldBrowser();deadline=performance.now()+10;}
    }
    const reward=progress-10*(s.ego.collisions-beforeCollisions)-50*(s.safety.current.counts.contacts-beforePeople)+(s.arrived?100:0)-(s.disabled?100:0);
    const result=this.result(i,progress,reward);
    if(samples)result.instruments=samples;
    return result;
  }
  result(ticks,progressM,reward){
    const s=this.sim,c=this.config,terminated=s.arrived||s.disabled,truncated=!terminated&&s.frame>=c.maxTicks;
    this.finished=terminated||truncated;
    const turn=c.onboard==='navigation'?s.nextTurn():null;
    const navigation=c.onboard==='navigation'?{limitMph:speedLimit(s.ego.edge.road),
      nextTurn:turn&&turn.side!=='arrive'?{direction:turn.side,distanceM:Math.max(0,Math.round(turn.distance/25)*25)}:null}:null;
    const reason=s.arrived?'arrived':s.disabled?'disabled':truncated?'time_limit':null;
    return {...(navigation?{navigation}:{}),episodeId:s.safety.current.episodeId,frame:s.frame,time:s.elapsed,reward,terminated,truncated,
      info:{ticks,reason,apiVersion:spec.version,simulatorVersion:spec.simulatorVersion,mapTimestamp:s.data.timestamp,seed:c.seed,progressM,gear:s.ego.gear,speedMps:s.ego.speed,collisions:s.ego.collisions,peopleHit:s.safety.current.counts.peopleHit,cyclistsHit:s.safety.current.counts.cyclistsHit,dismounts:s.safety.current.counts.dismounts,odometerM:s.ego.odometer,
        remainingM:s.remaining(),actorCount:s.actors.length,scenario:c,dt:DT}};
  }
  async observeLast(){
    if(this.snapshot)return this.snapshot;
    const g=this.gfx,c=this.config;
    const s=this.sim;
    // Finish only the bounded visible tile queue. Observation contents then
    // do not depend on how long the external policy spent thinking.
    while(g.city.update(s.ego.x,s.ego.z,g.quality,s.railGaps))await yieldBrowser();
    g.update(s);
    const cameras={};
    for(const id of c.cameras)cameras[id]=g.capture(id,c.width,c.width*9/16).toDataURL('image/jpeg',.83);
    this.snapshot={...this.last.result,cameras};
    return this.snapshot;
  }
}
