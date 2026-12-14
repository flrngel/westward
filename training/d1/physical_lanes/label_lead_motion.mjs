// Offline evaluator. Preserve a photographed leader's identity after it leaves the exported 45 m neighborhood.
import {createReadStream,createWriteStream,readFileSync,mkdirSync,writeFileSync} from 'node:fs';
import {once} from 'node:events';
import {createInterface} from 'node:readline';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';

const [source,archive,examples,output,rawSeed]=process.argv.slice(2),seed=Number(rawSeed);
if(![8421,17389,29443].includes(seed))throw Error('Independent native archive required');
const mod=f=>import(resolve(source,f+'.js'));
const {Network}=await mod('src/network'),{WalkingNetwork}=await mod('src/walking'),{Simulation}=await mod('src/simulation'),
 {terrainElevation}=await mod('src/terrain-profile'),{createRoadHeights}=await mod('src/city-roads'),
 {startModelRoute}=await mod('scripts/nike-commute/route-start'),{vehicleProfiles}=await mod('src/vehicle-contact'),
 {vehicleSample}=await mod('src/vehicle-sensors');
const load=k=>JSON.parse(gunzipSync(readFileSync(resolve(source,'public/data',k+'.json.gz'))));
const data=load('portland'),net=new Network(data),walk=new WalkingNetwork(data,load('crossings'),net),el=terrainElevation(data.terrain);
const sim=new Simulation(data,{elevation:el,roadElevation:createRoadHeights(data.roads,el)},net,walk,{ephemeral:true});
const segs=JSON.parse(readFileSync(resolve(archive,String(seed),'sections.json'))).segments;
const lines=p=>createInterface({input:createReadStream(p),crlfDelay:Infinity})[Symbol.asyncIterator]();
const wants=new Map();
for await(const l of lines(resolve(examples,seed+'.jsonl'))){
 const a=JSON.parse(l);if(a.seed!==seed)throw Error('Wrong image collection');
 if(!wants.has(a.section))wants.set(a.section,new Set());wants.get(a.section).add(a.frame);
}
mkdirSync(output,{recursive:true});
const file=createWriteStream(resolve(output,seed+'.jsonl')),report={seed,sections:[],matched:0,missing:0,unassociated:0};
for(const [section,frames] of wants){
 const base=resolve(archive,segs[section].directory),rec=JSON.parse(readFileSync(base+'/drive.result.json'));
 if(rec.trafficDensity!=='moderate')throw Error('Wrong traffic');
 sim.density=rec.trafficDensity;startModelRoute(sim,seed,rec.routeStartM||0);sim.lockstep=true;sim.setMode('agent');
 const drv=lines(base+'/drive.jsonl'),ev=lines(base+'/episodes/evaluator-traffic.jsonl');
 const before={lateral:0,speed:0},pending=new Map();let bus=[vehicleSample(sim.ego,before,0)],ticks=0,excluded=null;
 try{
  while(true){
   const dl=await drv.next(),el=await ev.next();if(dl.done!==el.done)throw Error('Divergent archive lengths');if(dl.done)break;
   const r=JSON.parse(dl.value),q=JSON.parse(el.value),e=sim.ego,f=sim.frame,c=Math.cos(e.yaw),s=Math.sin(e.yaw);
   if(f!==r.observationFrame||f!==q.frame||JSON.stringify(bus)!==JSON.stringify(r.samples))throw Error('Different wheel state at '+f);
   const scene=[];
   for(const a of sim.actors){const dx=a.x-e.x,dz=a.z-e.z,x=dz*s-dx*c,z=dx*s+dz*c;
    if(Math.abs(x)>24||z< -17||z>45||Math.abs(a.y-e.y)>5)continue;
    scene.push([a,x,z,(e.yaw-a.yaw)*180/Math.PI]);
   }
   if(scene.length!==q.actors.length||scene.some(([a,x,z,h],i)=>{const b=q.actors[i];return a.id!==b.actorId||a.kind!==b.kind||
       Math.hypot(x-b.center[0],z-b.center[1])>1e-6||Math.abs(h-b.axisDeg)>1e-6}))throw Error('Different traffic at '+f);
   if(frames.has(f)){
    let leader=null;
    for(const a of q.actors){
     const h=a.axisDeg*Math.PI/180,c=Math.abs(Math.cos(h)),s=Math.abs(Math.sin(h));
     const w=.5*(a.widthM*c+a.lengthM*s),l=.5*(a.lengthM*c+a.widthM*s),[x,z]=a.center,gap=z-l-2.33;
     if(z+l>0&&Math.abs(x)<=1.18+w&&(!leader||gap<leader.gap))leader={a,gap};
    }
    const a=leader?.a,valid=a&&['car','van','truck','bus'].includes(a.kind)&&Math.cos(a.axisDeg*Math.PI/180)>=.94&&
        !(q.fallen||[]).some(k=>Math.abs(k.person[0])<2.5&&Math.abs(k.person[1])<r.observation.vision.frontGapM+6);
    const base={seed,section,frame:f,camera:r.inputSHA256};
    if(!valid){file.write(JSON.stringify({...base,y:null,status:'no associated forward vehicle'})+'\n');report.unassociated++}
    else{
      const target=sim.actors.find(b=>b.id===a.actorId);
      pending.set(f,{base,actor:a.actorId,x:target.x,z:target.z,s,c,gap:Math.max(0,leader.gap),vel:[]});
    }
   }
   for(const [when,z] of pending){
    const dt=(f-when)/60;if(![.6,1.2,2.4].includes(dt))continue;
    const a=sim.actors.find(v=>v.id===z.actor);
    if(a)z.vel.push(((a.x-z.x)*z.s+(a.z-z.z)*z.c)/dt);
    if(dt===2.4){
     const ok=z.vel.length===3;if(ok)report.matched++;else report.missing++;
     file.write(JSON.stringify({...z.base,y:ok?[z.gap,Math.max(0,Math.min(...z.vel))]:null,
                    actor:z.actor,speeds:z.vel,status:ok?'physically tracked':'identity lost'})+'\n');pending.delete(when);
    }
   }
   sim.command(r.command);bus=[];
   while(sim.frame<r.operator.frame&&!sim.disabled&&!sim.arrived){sim.step(1/60);bus.push(vehicleSample(sim.ego,before,1/60))}
   if(sim.frame!==r.operator.frame||Math.abs(sim.ego.odometer-r.operator.odometerM)>1e-5)throw Error('Applied motion differs at '+f);
   ticks++;if(f>Math.max(...frames)+144)break;
  }
 }catch(err){excluded=String(err.message)}
 finally{await drv.return();await ev.return()}
 report.sections.push({section,ticks,excluded});console.log(seed,section,ticks,excluded||'matched');
}
file.end();await once(file,'finish');writeFileSync(resolve(output,seed+'-receipt.json'),JSON.stringify(report));
