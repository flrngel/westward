import {sceneFrame} from './scene-film.js';
import {loadMap} from '/src/load-map.js';
import {Graphics} from '/src/graphics.js';
import {Simulation} from '/src/simulation.js';
import {renderMap} from '/src/route-map.js';
import {shortStreet,streetName} from '/src/navigation.js';
import {CAMERAS} from '/src/rig.js';
import {install,ahead} from './driver.js';
import {DT} from '/src/experiment-spec.js';
import {vehicleSample} from '/src/vehicle-sensors.js';
import {bodyGap,vehicleFootprint} from '/src/vehicle-contact.js';
import {onboardItinerary} from '/src/onboard-itinerary.js';
import {startModelRoute} from './route-start.js';
import {commute} from './traffic.js';
import {referenceGeometry,routeSignalCrossings,contactOutcomes} from './operator-reference.js';

const width=1600,height=900,deg=180/Math.PI;
const views=[
  ['front-main',0,0,1280,720],['front-wide',1280,0,320,180],
  ['front-narrow',1280,180,320,180],['rear',1280,360,320,180],
  ['left-repeater',0,720,320,180],['left-pillar',320,720,320,180],
  ['right-pillar',640,720,320,180],['right-repeater',960,720,320,180]
].map(([id,x,y,w,h])=>({camera:CAMERAS.find(c=>c.id===id),x,y,w,h}));

export async function run({modelDrive=false,captureTicks=24,trainingLaneTrials=false,trafficDensity,seed=8421,routeStartM=0}={}){
  const {data,net,walking}=await loadMap();
  const g=new Graphics(document.querySelector('canvas'),data,'studio');
  const s=new Simulation(data,g.city,net,walking,{ephemeral:true});
  if(trafficDensity)s.density=trafficDensity;
  let trip;
  if(modelDrive){
    trip=startModelRoute(s,seed,routeStartM);
  }else{
    s.reset('burnside','nike',seed);
    install(s,2);commute(s);
    const trafficStep=s.driveVehicle.bind(s);
    s.driveVehicle=dt=>{
      const e=s.ego,left=s.choices[s.selectedRoute].lengths[s.routeIndex]-e.t*e.edge.length;
      if(left<125){
        const stopSpeed=s.arrived?0:Math.sqrt(2*1.45*Math.max(1,left-8));
        e.intent={pace:Math.min(1,stopSpeed/((Number(e.edge.road.speedMph)||35)*.44704*e.cruiseRatio))};
      }
      trafficStep(dt);
    };
  }
  s.lockstep=true;s.setMode('agent');
  const finished=()=>s.arrived&&s.ego.speed<.05;
  g.sun.shadow.mapSize.set(1024,1024);
  g.renderer.setPixelRatio(1);g.renderer.setSize(width,height,false);
  const film=document.createElement('canvas'),nav=document.createElement('canvas');
  film.width=width;film.height=height;
  const c=film.getContext('2d',{alpha:false});
  const ink='#f6faf7',muted='#b4c8c1',mint='#aaf0cd',dark='#14201e';
  function text(str,x,y,size,color=ink,weight=550){
    c.fillStyle=color;c.font=weight+' '+size+'px system-ui';c.fillText(str,x,y);
  }
  function card(x,y,w,h){
    c.fillStyle='rgba(12,24,23,.90)';c.beginPath();c.roundRect(x,y,w,h,6);c.fill();
  }
  const clock=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
  const signed=n=>(n>=0?'+':'')+n.toFixed(1)+'°';
  function expose(){
    const e=s.ego;
    while(g.city.update(e.x,e.z,'studio',s.railGaps)){}
    g.update(s);
    // All eight exposures share one unchanged world pose and shadow map. Render
    // directly into one framebuffer and read it only after the entire set.
    g.renderer.setScissorTest(true);
    for(const {camera,x,y,w,h} of views){
      g.renderer.setViewport(x,height-y-h,w,h);g.renderer.setScissor(x,height-y-h,w,h);
      g.alignSensor(g.sensor,camera,w/h);g.render(g.sensor);
    }
    g.renderer.setScissorTest(false);
  }
  const sensors=document.createElement('canvas');
  sensors.width=1280;sensors.height=540;
  const sensorContext=sensors.getContext('2d',{alpha:false});
  const before={lateral:0,speed:0};
  let samples=modelDrive?[vehicleSample(s.ego,before,0)]:[];
  let lastSensorFrame=-1;
  function observe(){
    expose();lastSensorFrame=s.frame;
    // One 640x360 front camera plus seven 320x180 views, without overlays.
    for(const [i,v] of views.entries()){
      const w=i===0?640:320,h=i===0?360:180;
      const x=i===0?0:i<=4?640+((i-1)%2)*320:(i-5)*320;
      const y=i===0?0:i<=4?Math.floor((i-1)/2)*180:360;
      sensorContext.drawImage(g.canvas,v.x,v.y,v.w,v.h,x,y,w,h);
    }
    const packet={jpeg:sensors.toDataURL('image/jpeg',.94).split(',')[1],samples};
    samples=[];
    return packet;
  }
  function snapshot(policy=null,endReason=null,render=true){
    const e=s.ego;
    const cars=ahead(s),speed=e.speed*2.23693629,miles=e.odometer/1609.344;
    const street=shortStreet(streetName(e.edge));
    const decision=policy?policy.label:finished()?'Arrived at Nike WHQ':s.remaining()<90?'Approaching entrance':
      e.merge?'Changing lanes':speed<.34?'Waiting for clearance':e.brake?'Braking':
      e.indicator==='left'?'Turning left':e.indicator==='right'?'Turning right':
      e.cruise<e.desired*.78&&cars.length?'Following traffic':'Cruising';
    const info={
      frame:s.frame,simSeconds:s.elapsed,miles,speedMph:speed,street,decision,
      noseUpDeg:-e.pitch*deg,leftUpDeg:e.roll*deg,ahead:cars.length,
      distanceToGoalM:Math.hypot(e.x-s.goal.x,e.z-s.goal.z),arrived:finished(),
      ...(modelDrive?{collisions:e.collisions,contacts:{...s.safety.current.counts},motion:e.motion,
        disabled:s.disabled,remainingM:s.remaining(),atGoal:s.arrived,odometerM:e.odometer,
        actualCommand:{...s.actions,...(policy?.command.gear?{gear:e.gear}:{})},traffic:s.actors.length,trafficDensity:s.density,trafficSeed:s.initialSeed,...(routeStartM?{routeStartM}:{}),episodeId:s.safety.current.episodeId}:{})
    };
    if(!render)return {info};
    expose();
    c.drawImage(g.canvas,0,0);
    c.strokeStyle='#25312e';c.lineWidth=2;
    for(const {camera,x,y,w,h} of views){
      c.strokeRect(x+1,y+1,w-2,h-2);
      const primary=camera.id==='front-main',name=camera.label.toUpperCase();
      const font=primary?17:14;c.font='650 '+font+'px system-ui';
      const tag=Math.ceil(c.measureText(name).width)+22;
      card(x+10,y+10,primary?tag+47:tag,primary?32:26);
      text(name,x+20,y+(primary?32:29),font,ink,650);
      if(primary)text(modelDrive?'8×':'16×',x+tag+15,y+32,16,mint,650);
    }
    card(18,607,modelDrive?535:405,94);
    text(modelDrive?'LIQUID AI  D1-2B   /   VISION + VEHICLE SENSORS':'RULE-BASED DRIVER',33,629,14,muted,650);
    text(Math.round(speed)+' mph',33,661,26);text(decision,154,660,19,mint);
    text(policy?'Steer '+policy.command.steer.toFixed(2)+'     Gas '+Math.round(100*policy.command.throttle)+'%     Brake '+Math.round(100*policy.command.brake)+'%':s.arrived?'Bowerman Drive entrance':street,33,685,17);
    if(policy?.summary){
      card(18,542,685,57);text('RECONSTRUCTED FROM SENSORS',33,563,12,muted,650);
      text(policy.summary,33,585,17);
    }
    renderMap(nav,s,'follow',null,{width:316,height:152});
    c.fillStyle=dark;c.fillRect(1280,540,320,360);
    c.drawImage(nav,1282,542,316,152);
    text('TO  NIKE WORLD HEADQUARTERS',1292,713,13,muted,650);
    text('BURNSIDE BRIDGE → NIKE WHQ',1298,750,14,mint,650);
    text(miles.toFixed(2)+' mi',1298,790,26);text(clock(s.elapsed),1465,790,24);
    text('DISTANCE',1298,811,12,muted);text('SIM TIME',1465,811,12,muted);
    text(signed(-e.pitch*deg),1298,855,24);text(signed(e.roll*deg),1465,855,24);
    text('PITCH  /  NOSE UP +',1298,878,12,muted);text('BANK  /  LEFT UP +',1465,878,12,muted);
    if(endReason){
      card(355,278,570,142);
      text(s.arrived?'DESTINATION REACHED':'DRIVE ENDED BEFORE NIKE',379,312,18,mint,700);
      text(endReason,379,350,23);
      text(Math.round(e.odometer)+' m driven   ·   '+e.collisions+' collisions   ·   '+
        s.safety.current.counts.peopleHit+' people hit',379,388,18,muted);
    }
    return {jpeg:film.toDataURL('image/jpeg',.89).split(',')[1],info};
  }
  if(modelDrive){
    let lastReference, trainingCapture, trainingScout, trainingLabeler;
    let captureId=0;
    let auditSignals=routeSignalCrossings(s);
    function step(command,clearance=null){
      const crossings=[];
      s.command(command);
      for(let tick=0;tick<12&&!s.disabled&&!s.arrived;tick++){
        s.step(DT);
        auditSignals(crossings);
        if(clearance){
          for(const a of s.actors){
            if(Math.abs(a.y-s.ego.y)>3 || Math.hypot(a.x-s.ego.x,a.z-s.ego.z)>16)continue;
            const body=vehicleFootprint(a.kind)??{width:.55,length:.55};
            const gap=bodyGap(s.ego,a,body);
            const group=a.kind==='bike'||a.kind==='pedestrian'?'person':'vehicle';
            if(gap<clearance[group].gapM){
              clearance[group]={gapM:gap,id:a.id,kind:a.kind,frame:s.frame,speedMps:s.ego.speed};
            }
          }
        }
        samples.push(vehicleSample(s.ego,before,DT));
      }
      return crossings;
    }
    return {
      observe,itinerary:onboardItinerary(trip.route,trip.start,net),
      // The standalone training recorder opts in. No policy observation or scored recorder can request a fork.
      ...(trainingLaneTrials ? {
        async saveTrainingView() {
          if(trainingCapture)throw Error('Release the previous training view first');
          const {recorder}=await import('../../training/d1/physical_lanes/snapshot.mjs');
          expose();
          const op=recorder(s),models=new Map(g.models);
          const phases=[g.egoMesh,...models.values()].map(mesh=>{
            const m=mesh.userData.motion;
            return {mesh,angle:m.angle,previousTime:m.previousTime,fall:m.fall,children:[...mesh.children]};
          });
          trainingCapture={id:++captureId,op,world:op.snap(),bus:structuredClone(samples),
            motion:{...before},lastReference,generation:s.generation,models,phases,tileOrigin:g.city.captureTileOrigin(),signalCenter:[...g.streetSignals.center]};
          return captureId;
        },
        restoreTrainingView(id) {
          const c=trainingCapture;
          if(!c||id!==c.id||c.generation!==s.generation)throw Error('Unknown training view');
          c.op.restore(c.world);Object.assign(before,c.motion);samples=structuredClone(c.bus);
          lastReference=c.lastReference;auditSignals=routeSignalCrossings(s);
          g.city.restoreTileOrigin(c.tileOrigin,s.railGaps);
          // Wheel and pedestrian animation accumulates relative to the last display time.
          for(const [key,mesh] of g.models)if(c.models.get(key)!==mesh)g.scene.remove(mesh);
          g.models=new Map(c.models);
          for(const mesh of g.models.values())if(mesh.parent!==g.scene)g.scene.add(mesh);
          for(const {mesh,angle,previousTime,fall,children} of c.phases){
            const m=mesh.userData.motion;
            if(m.fall!==fall){mesh.clear();mesh.add(...children);m.fall=fall;}
            m.angle=angle;m.previousTime=previousTime;
          }
          if(g.streetSignals.center.some((q,i)=>q!==c.signalCenter[i])){
            g.streetSignals.rebuild(Object.assign(Object.create(s),{ego:{...s.ego,x:c.signalCenter[0],z:c.signalCenter[1]}}));
          }
        },
        releaseTrainingView(id) {
          if(!trainingCapture||id!==trainingCapture.id)throw Error('Unknown training view');
          trainingCapture=null;
        },
        takeTrainingInstruments() {
          const interval = samples;
          samples = [];
          return interval;
        },
        trainingTrafficPose() {
          // Detached motion labels. This method is absent from the native driving recorder.
          const e=s.ego;
          return {frame:s.frame,observer:[e.x,e.z,e.yaw],actors:s.actors.filter(a=>
            Math.abs(a.y-e.y)<5 && Math.hypot(a.x-e.x,a.z-e.z)<100).map(a=>{
            const shape=vehicleFootprint(a.kind);
            return [a.id,a.kind,a.x,a.z,a.yaw,shape?.width??.55,shape?.length??.55];
          })};
        },
        async approachPaceExample(seed, mph, seconds) {
          const {approach}=await import('../../training/d1/physical_lanes/approach_pace.mjs');
          return approach(s,trip,net,seed,mph,seconds);
        },
        async createDemonstrationSearch(seed,lookahead=false) {
          const {search}=await import('../../training/d1/physical_lanes/browser_demonstration.mjs');
          return search(s,trip,net,seed,lookahead);
        },
        async trainingSurfaceLabels() {
          if(lastSensorFrame!==s.frame)throw Error('Photograph this pose before requesting detached labels');
          if(!trainingLabeler){
            const {makeSurfaceLabeler}=await import('../../training/d1/physical_lanes/visible_surface_labels.mjs');
            trainingLabeler=makeSurfaceLabeler(g);
          }
          return trainingLabeler.capture();
        },
        closeSurfaceLabels() {trainingLabeler?.dispose();trainingLabeler=null;},
        async scoutOpportunities(job) {
          const {scout}=await import('../../training/d1/physical_lanes/opportunity_scout.mjs');
          trainingScout=scout(s,trip,net,job);return trainingScout.info;
        },
        verifyOpportunity(frame) {return trainingScout.verify(frame);},
        async placeValidationReturn(seed) {
          if(![363017,353017,353039].includes(seed)||routeStartM!==207)throw Error('Expected a validation placement');
          const {placement}=await import('../../training/d1/physical_lanes/approach_source.mjs');
          return placement(s,trip,net,seed,true);
        },
        async measureLaneReturn(job) {
          const {compareReturn}=await import('../../training/d1/physical_lanes/return_lane.mjs');
          return compareReturn(s,trip,net,job);
        },
        async measureGapPreparation(job) {
          const {compareGap}=await import('../../training/d1/physical_lanes/prepare_gap.mjs');
          return compareGap(s,trip,net,job);
        },
        async measureNativeOptionClock(job) {
          const {measure}=await import('../../training/d1/physical_lanes/native_option_clock.mjs');
          return measure(s,trip,net,job);
        },
        async measureTeacherWait(job) {
          const {measure}=await import('../../training/d1/physical_lanes/teacher_wait.mjs');
          return measure(s,trip,net,job);
        },
        async continueTrainingLane() {
          const {continueStraight}=await import('../../training/d1/physical_lanes/browser_fork.mjs');
          return continueStraight(s,trip,net);
        },
        async compareLane(side, approximateStation, reverse = false, seconds = 65, lift = false) {
        const {compare} = await import('../../training/d1/physical_lanes/browser_fork.mjs');
        return compare(s, trip, net, side, approximateStation, reverse, seconds, lift);
      }} : {}),
      // Reuse the renderer across independent, operator-side branch evaluations.
      resetTrial(options){
        if(trainingCapture)throw Error('Release the training view before resetting');
        routeStartM=options.station;
        trip=startModelRoute(s,options.seed,routeStartM);
        s.setMode('agent');
        auditSignals=routeSignalCrossings(s);
        before.lateral=before.speed=0;
        samples=[vehicleSample(s.ego,before,0)];
        lastReference=null;
        this.itinerary=onboardItinerary(trip.route,trip.start,net);
        return this.itinerary;
      },
      trialStep(command){
        const clearance={person:{gapM:99},vehicle:{gapM:99}};
        const crossings=step(command,clearance);
        const {info}=snapshot({command},null,false);
        info.signalCrossings=crossings;
        return {info,traffic:referenceGeometry(s,{trafficOnly:true}),clearance};
      },
      trialState(){
        return {traffic:referenceGeometry(s,{trafficOnly:true}),samples,remainingM:s.remaining()};
      },
      async end(policy,reason){
        const {info}=snapshot(policy,reason,false);
        renderMap(nav,s,'follow',null,{width:316,height:152});
        return sceneFrame(film,sensors,nav,policy,info,reason,lastReference);
      },
      async advance(policy){
        // The model already submitted its action. The reference uses the
        // pre-action pose, matching the camera exposure in this frame.
        const reference=referenceGeometry(s);
        lastReference=reference;
        const crossings=step(policy.command);
        const shot=snapshot(policy,null,false);
        if(crossings.length)shot.info.signalCrossings=crossings;
        if(s.frame%captureTicks===0||s.disabled||s.arrived){
          renderMap(nav,s,'follow',null,{width:316,height:152});
          shot.jpeg=await sceneFrame(film,sensors,nav,policy,shot.info,null,reference);
        }
        if(reference.frame%120===0||s.disabled||s.arrived)shot.reference=reference;
        return shot;
      },
      replay(rows,traffic=false){
        const output=[];
        for(const row of rows){
          if(row.start!==s.frame)throw Error('Non-contiguous checkpoint at '+s.frame);
          if(!s.frame)s.safety.current.episodeId=row.episodeId;
          while(g.city.update(s.ego.x,s.ego.z,'studio',s.railGaps)){}
          const target=traffic?referenceGeometry(s,{trafficOnly:true}):null;
          const incidentStart=s.safety.current.events.length;
          samples=[];
          step(row.command);
          if(target){target.incidentsAfterControl=contactOutcomes(s,incidentStart);output.push(target);}
          if(row.end!==s.frame||Math.abs(row.odometerM-s.ego.odometer)>.0001||
             Math.abs(row.speedMph-s.ego.speed*2.23693629)>.0001||
             row.collisions!==s.ego.collisions||row.peopleHit!==s.safety.current.counts.peopleHit){
            throw Error('Checkpoint replay diverged at frame '+s.frame);
          }
        }
        if(traffic)return output;
      }
    };
  }
  return {snapshot,advance(){
    for(let n=0;n<40&&!finished();n++)s.step(1/60);
    return snapshot();
  }};
}
