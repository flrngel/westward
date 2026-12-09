// Audit the archival physical scene before adding any detached training-only labels.
import {readFileSync,createReadStream,createWriteStream,renameSync,mkdirSync,existsSync} from 'node:fs';import {createInterface} from 'node:readline';import {resolve} from 'node:path';import {gunzipSync} from 'node:zlib';import {once} from 'node:events';
const [source, corpus, output, seedArg] = process.argv.slice(2);
if(!seedArg)throw Error('Usage: node replay_traffic_labels.mjs ARCHIVED_SOURCE CORPUS OUTPUT SEED');
const root=resolve(source);const mod=f=>import(root+'/'+f+'.js');
const {Network}=await mod('src/network'),{WalkingNetwork}=await mod('src/walking'),{Simulation}=await mod('src/simulation'),{terrainElevation}=await mod('src/terrain-profile'),{createRoadHeights}=await mod('src/city-roads'),{startModelRoute}=await mod('scripts/nike-commute/route-start'),{vehicleProfiles}=await mod('src/vehicle-contact'),{vehicleSample}=await mod('src/vehicle-sensors');
const data=f=>JSON.parse(gunzipSync(readFileSync(root+'/public/data/'+f+'.json.gz')));
const d=data('portland'),net=new Network(d),walk=new WalkingNetwork(d,data('crossings'),net),el=terrainElevation(d.terrain),rh=createRoadHeights(d.roads,el);
const seed=Number(seedArg);if(![8421,17389,29443].includes(seed))throw Error('Independent data only');
const ep=resolve(corpus),out=resolve(output);mkdirSync(out,{recursive:true});const manifest=JSON.parse(readFileSync(ep+'/'+seed+'/sections.json','utf8'));const sim=new Simulation(d,{elevation:el,roadElevation:rh},net,walk,{ephemeral:true});
const lines=file=>createInterface({input:createReadStream(file),crlfDelay:Infinity})[Symbol.asyncIterator]();
for(const [index,seg]of manifest.segments.entries()){
 const prefix=ep+'/'+seg.directory,rec=JSON.parse(readFileSync(prefix+'/drive.result.json','utf8'));const dest=out+'/'+seed+'-'+index+'.jsonl';const matched=dest.replace('.jsonl','.verified-prefix.jsonl');
 if(existsSync(dest)||existsSync(matched))throw Error('Use a fresh output directory for this seed');
 sim.density=rec.trafficDensity;const {start,route}=startModelRoute(sim,seed,rec.routeStartM||0);sim.lockstep=true;sim.setMode('agent');
 const log=lines(prefix+'/drive.jsonl'),truth=lines(prefix+'/episodes/evaluator-traffic.jsonl');const sink=createWriteStream(dest+'.partial');let count=0;const before={lateral:0,speed:0};let samples=[vehicleSample(sim.ego,before,0)];
 try{
  while(true){
   const a=await log.next(),b=await truth.next();if(a.done!==b.done)throw Error('Unaligned length');if(a.done)break;
   const row=JSON.parse(a.value),ref=JSON.parse(b.value),e=sim.ego,c=Math.cos(e.yaw),ss=Math.sin(e.yaw);
   if(row.observationFrame!==sim.frame||ref.frame!==sim.frame||JSON.stringify(samples)!==JSON.stringify(row.samples))throw Error('Physics or bus mismatch at '+sim.frame);
   const actors=[];for(const car of sim.actors){
    const dx=car.x-e.x,dz=car.z-e.z,x=dz*ss-dx*c,z=dx*ss+dz*c;if(Math.abs(x)>38||z< -28||z>120||Math.abs(car.y-e.y)>12)continue;
    const body=vehicleProfiles[car.kind]??(car.kind==='bike'?{width:.65,length:1.9}:{width:.55,length:.55});
    actors.push({actorId:car.id,kind:car.kind,center:[x,z],axisDeg:(e.yaw-car.yaw)*180/Math.PI,widthM:body.width,lengthM:body.length,dy:car.y-e.y,speed:car.speed??0,
     road:car.edge?.road?.wayId??null,brake:car.brake??0,indicator:car.indicator??'off',merged:!!car.merge});
   }
   const narrow=actors.filter(c=>Math.abs(c.center[0])<=24&&c.center[1]>=-17&&c.center[1]<=45&&Math.abs(c.dy)<=5);
   if(narrow.length!==ref.actors.length||narrow.some((c,i)=>{const t=ref.actors[i];return c.actorId!==t.actorId||c.kind!==t.kind||Math.hypot(c.center[0]-t.center[0],c.center[1]-t.center[1])>1e-6||Math.abs(c.axisDeg-t.axisDeg)>1e-6}))throw Error('Actor geometry mismatch at '+sim.frame);
   // Absolute pose belongs to the detached evaluator and must not enter the model packet.
   const packet={frame:sim.frame,actors:actors.filter(a=>a.center[1]>-10&&a.center[1]<62&&Math.abs(a.center[0])<15&& a.kind!=='pedestrian'&&a.kind!=='bike').map(a=>[a.actorId,a.kind,a.center,a.axisDeg,a.lengthM,a.widthM,a.speed,a.indicator,a.brake,a.merged])};
   samples=[];sim.command(row.command);while(sim.frame<row.operator.frame&&!sim.disabled&&!sim.arrived){sim.step(1/60);samples.push(vehicleSample(e,before,1/60));}
   if(sim.frame!==row.operator.frame||Math.abs(e.odometer-row.operator.odometerM)>.00001||Math.abs(e.speed*2.23693629-row.operator.speedMph)>.00001)throw Error('Divergent applied receipt at '+sim.frame);
   if(!(packet.frame%24)&&!sink.write(JSON.stringify(packet)+'\n'))await once(sink,'drain');
   count++;
  }
  sink.end();await once(sink,'finish');renameSync(dest+'.partial',dest);
  console.log('Verified complete section',seed,index,count);
 } catch(e){
  sink.end();await once(sink,'finish');
  if(!String(e.message).match(/mismatch|Divergent|Unaligned length/))throw e;
  renameSync(dest+'.partial',matched);
  console.warn('Verified prefix only',seed,index,count,e.message);
 }
}
