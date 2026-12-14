import {waitTrials} from './wait_trial.mjs';
import {studentTeacher} from './student_teacher.mjs';
import {laneTrial} from './return_trial.mjs';
import {continuation} from './continuation.mjs';
import {decisionTrial} from './decision_trial.mjs';
// Audit the archival physical scene before adding any detached training-only labels.
import {writeFileSync,readFileSync,createReadStream,createWriteStream,renameSync,mkdirSync,existsSync} from 'node:fs';import {createInterface} from 'node:readline';import {resolve} from 'node:path';import {gunzipSync} from 'node:zlib';
const [source, corpus, output, seedArg, jobsPath, maxArg] = process.argv.slice(2);
if(!jobsPath)throw Error('Usage: node replay.mjs ARCHIVED_SOURCE CORPUS OUTPUT SEED JOBS [LAST_FRAME]');
const maxFrames=Number(maxArg)||0;
const root=resolve(source);const mod=f=>import(root+'/'+f+'.js');
const {Network}=await mod('src/network'),{WalkingNetwork}=await mod('src/walking'),{Simulation}=await mod('src/simulation'),{terrainElevation}=await mod('src/terrain-profile'),{createRoadHeights}=await mod('src/city-roads'),{startModelRoute}=await mod('scripts/nike-commute/route-start'),{vehicleProfiles}=await mod('src/vehicle-contact'),{vehicleSample}=await mod('src/vehicle-sensors');
const data=f=>JSON.parse(gunzipSync(readFileSync(root+'/public/data/'+f+'.json.gz')));
const d=data('portland'),net=new Network(d),walk=new WalkingNetwork(d,data('crossings'),net),el=terrainElevation(d.terrain),rh=createRoadHeights(d.roads,el);
const seed=Number(seedArg);if(![8421,17389,29443].includes(seed))throw Error('Independent data only');
const ep=resolve(corpus),out=resolve(output);mkdirSync(out,{recursive:true});const manifest=JSON.parse(readFileSync(ep+'/'+seed+'/sections.json','utf8'));const sim=new Simulation(d,{elevation:el,roadElevation:rh},net,walk,{ephemeral:true});
const lines=file=>createInterface({input:createReadStream(file),crlfDelay:Infinity})[Symbol.asyncIterator]();

const {speedTrial}=await import('./speed_trial.mjs');
const {road,trial}=await import('./reference_follower.mjs'),{recorder}=await import('./snapshot.mjs');
const {onboardItinerary}=await mod('src/onboard-itinerary'),{routeSignalCrossings,referenceGeometry}=await mod('scripts/nike-commute/operator-reference');
const mod34={routeSignalCrossings,referenceGeometry,vehicleProfiles},results=out;
const jobs=JSON.parse(readFileSync(jobsPath)).filter(j=>j.seed===seed);
for(const [index,seg]of manifest.segments.entries()){
 const prefix=ep+'/'+seg.directory,rec=JSON.parse(readFileSync(prefix+'/drive.result.json','utf8'));const work=jobs.filter(j=>j.section===index&&!existsSync(results+'/'+seed+'-'+index+'-'+j.frame+'.json'));if(!work.length)continue;
 const plans=new Map(work.map(j=>[j.frame,j])),endFrame=Math.max(...plans.keys());
 sim.density=rec.trafficDensity;const {start,route}=startModelRoute(sim,seed,rec.routeStartM||0);sim.lockstep=true;sim.setMode('agent');
 const fork=recorder(sim),itinerary=onboardItinerary(route,start,net),rr=road(itinerary,start);const fp=()=>JSON.stringify([sim.frame,sim.seed,sim.ego.x,sim.ego.z,sim.ego.speed,sim.ego.yaw,sim.safety.current.counts,sim.actors.map(a=>[a.id,a.x,a.y,a.z,a.yaw,a.speed,a.cruise])]);
 const geo=work.filter(j=>j.side).map(j=>({frame:j.frame,remaining:rr.span(j.station,j.side)[1]-j.station,signal:itinerary.lights.find(z=>z>j.station)-j.station}));writeFileSync(out+'/geo-'+seed+'-'+index+'.json',JSON.stringify(geo));
 const log=lines(prefix+'/drive.jsonl'),truth=lines(prefix+'/episodes/evaluator-traffic.jsonl');let count=0;const before={lateral:0,speed:0};let samples=[vehicleSample(sim.ego,before,0)];
 try{
  while(true){
   const a=await log.next(),b=await truth.next();if(a.done!==b.done)throw Error('Unaligned length');if(a.done)break;
   const row=JSON.parse(a.value),ref=JSON.parse(b.value);let e=sim.ego;const c=Math.cos(e.yaw),ss=Math.sin(e.yaw);
   if(row.observationFrame!==sim.frame||ref.frame!==sim.frame||JSON.stringify(samples)!==JSON.stringify(row.samples))throw Error('Physics or bus mismatch at '+sim.frame);
   const actors=[];for(const car of sim.actors){
    const dx=car.x-e.x,dz=car.z-e.z,x=dz*ss-dx*c,z=dx*ss+dz*c;if(Math.abs(x)>38||z< -28||z>120||Math.abs(car.y-e.y)>12)continue;
    const body=vehicleProfiles[car.kind]??(car.kind==='bike'?{width:.65,length:1.9}:{width:.55,length:.55});
    actors.push({actorId:car.id,kind:car.kind,center:[x,z],axisDeg:(e.yaw-car.yaw)*180/Math.PI,widthM:body.width,lengthM:body.length,dy:car.y-e.y,speed:car.speed??0,
     road:car.edge?.road?.wayId??null});
   }
   const narrow=actors.filter(c=>Math.abs(c.center[0])<=24&&c.center[1]>=-17&&c.center[1]<=45&&Math.abs(c.dy)<=5);
   if(narrow.length!==ref.actors.length||narrow.some((c,i)=>{const t=ref.actors[i];return c.actorId!==t.actorId||c.kind!==t.kind||Math.hypot(c.center[0]-t.center[0],c.center[1]-t.center[1])>1e-6||Math.abs(c.axisDeg-t.axisDeg)>1e-6}))throw Error('Actor geometry mismatch at '+sim.frame);
   // Absolute pose belongs to the detached evaluator and must not enter the model packet.
   if(plans.has(sim.frame)){
    const job=plans.get(sim.frame);if(job.exposureSHA256!==row.inputSHA256)throw Error('Unmatched exposure');const base=fork.snap(),same=fp();
    if(job.type==='native_wait'||job.type==='learned_lane_preview'){
      if(job.pixels!==row.modelViewSHA256)throw Error('Different wait exposure');
      let occupied=0;
      if(job.type==='learned_lane_preview'){
        const loc=rr.project(e.x,e.z,rr.index(job.station),-40,55);
        if(Math.abs(loc.side)>1.15) {
          const side=Math.sign(loc.side),span=rr.span(loc.s,side);
          if(span[1]>loc.s&&Math.abs(loc.side-side*span[2])<1.15)occupied=side;
        }
      }
      const runs=waitTrials(sim,rr,job,mod34,vehicleSample,fork,base,fp,same,occupied);
      writeFileSync(results+'/'+seed+'-'+index+'-'+job.frame+'.json',JSON.stringify({job,exposureSHA256:row.inputSHA256,modelViewSHA256:row.modelViewSHA256,runs}));
    }else if(job.type==='d1_student_teacher'){
      if(job.pixels!==row.modelViewSHA256)throw Error('Different decision image');
      const arms={};
      for(const name of ['student','teacher','teacher','student']){
        const value=studentTeacher(sim,rr,job,mod34,name==='teacher');
        if(arms[name]&&JSON.stringify(arms[name])!==JSON.stringify(value))throw Error('Nonrepeatable tutor comparison');
        arms[name]=value;fork.restore(base);if(fp()!==same)throw Error('Native traffic changed after tutor branch');
      }
      writeFileSync(results+'/'+seed+'-'+index+'-'+job.frame+'.json',JSON.stringify({job,modelViewSHA256:row.modelViewSHA256,exposureSHA256:row.inputSHA256,arms}));
      console.log('paired student/tutor',seed,index,job.frame);
    }else if(job.type==='moving_queue_pair') {
      if(![-1,1].includes(job.side)||job.pixels!==row.modelViewSHA256)throw Error('Unmatched photographed lane decision');
      const arms={};const loc=rr.project(sim.ego.x,sim.ego.z,rr.index(job.station),-50,65);
      for(const [name,side] of [['keep',0],['shift',job.side]]) {
        arms[name]=laneTrial(sim,rr,loc.s,side,mod34,180);
        fork.restore(base);if(fp()!==same)throw Error('A lane comparison altered its source');
      }
      writeFileSync(results+'/'+seed+'-'+index+'-'+job.frame+'.json',JSON.stringify({job,frame:sim.frame,
        exposureSHA256:row.inputSHA256,modelViewSHA256:row.modelViewSHA256,...arms}));
    } else {
    const speedProfile=job.type==='path_range',pairedDecision=job.type==='d1_brake_advance';
    if(speedProfile && (job.steering.length!==10 || job.steering.some(v=>!Number.isFinite(v)||Math.abs(v)>1) || !Number.isFinite(job.target) || !Number.isFinite(job.nominal)))throw Error('Invalid speed trial');
    const keep=pairedDecision?decisionTrial(sim,rr,job,false,mod34):speedProfile?speedTrial(sim,job,false,mod34):trial(sim,rr,job.station,0,mod34);fork.restore(base);if(fp()!==same)throw Error('Initial following state changed');
    const shift=pairedDecision?decisionTrial(sim,rr,job,true,mod34):speedProfile?speedTrial(sim,job,true,mod34):trial(sim,rr,job.station,job.side,mod34);fork.restore(base);if(fp()!==same)throw Error('Initial changing state changed');
    const {exposureSHA256: expected, ...sourceJob}=job;const report={job:sourceJob,frame:sim.frame,exposureSHA256:row.inputSHA256,modelViewSHA256:row.modelViewSHA256,keep,shift};
    if(job.followFor24Seconds){
      report.follow=[];
      for(const go of [false,true]){
        report.follow.push(continuation(sim,rr,job,go,mod34));
        fork.restore(base);if(fp()!==same)throw Error('Traffic changed across the continuing trial');
      }
    }
    e=sim.ego;
    writeFileSync(results+'/'+seed+'-'+index+'-'+job.frame+'.json',JSON.stringify(report));console.log('actual branches',seed,index,job.frame,keep.progress??keep.invalid,shift.progress??shift.invalid);
    }
   }
   e=sim.ego;
   samples=[];sim.command(row.command);while(sim.frame<row.operator.frame&&!sim.disabled&&!sim.arrived){sim.step(1/60);samples.push(vehicleSample(e,before,1/60));}
   if(sim.frame!==row.operator.frame||Math.abs(e.odometer-row.operator.odometerM)>.00001||Math.abs(e.speed*2.23693629-row.operator.speedMph)>.00001)throw Error('Divergent applied receipt at '+sim.frame);
   count++;
   if(sim.frame>endFrame||maxFrames&&sim.frame>=maxFrames)break
  }
  console.log('restored recorded exposures',seed,index,count,sim.frame);
 }catch(err){console.log('EXCLUDED remaining section',seed,index,count,err.stack);process.exitCode=1;}
}
