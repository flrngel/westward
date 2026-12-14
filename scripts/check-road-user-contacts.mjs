// Run against Vite. Optional frame directory captures the operator camera for replay.
import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

const [url='http://localhost:5173', frames, mode] = process.argv.slice(2);
const browser = await chromium.launch({channel:'chrome', args:['--use-angle=metal']});
try {
  const page = await browser.newPage({viewport:{width:880,height:500},deviceScaleFactor:1});
  await page.route('**/impact-check', route=>route.fulfill({contentType:'text/html',
    body:'<style>*{margin:0}canvas{display:block;width:880px;height:500px}</style><canvas></canvas>'}));
  await page.goto(url+'/impact-check');
  await page.evaluate(async()=>{
    const {loadMap}=await import('/src/load-map.js');
    const {Graphics}=await import('/src/graphics.js');
    const {Simulation}=await import('/src/simulation.js');
    const {data,net,walking}=await loadMap();
    const canvas=document.querySelector('canvas'), gfx=new Graphics(canvas,data,'studio');
    const sim=new Simulation(data,gfx.city,net,walking,{ephemeral:true});
    window.encounter=kind=>{
      sim.density='empty';sim.reset('burnside','nike');
      const ego=sim.ego, heading=ego.yaw, ux=Math.sin(heading),uz=Math.cos(heading);
      const cx=ego.x+ux*8,cz=ego.z+uz*8,cy=sim.city.roadElevation(ego.edge.road,cx,cz);
      const speed=kind==='bike'?3.2:1.2;
      const actor={id:'npc-1',kind,color:'#217c92',yaw:heading+Math.PI/2,speed,brake:0,indicator:'off'};
      const place=()=>{
        const side=(sim.elapsed-.7)*speed+.12;
        actor.x=cx+uz*side;actor.z=cz-ux*side;actor.y=sim.city.roadElevation(ego.edge.road,actor.x,actor.z);
      };
      place();sim.actors=[actor];sim.trafficUpdate=()=>{};
      const ordinary=Simulation.prototype.advanceActor;
      sim.advanceActor=(a,dt)=>a.injury?ordinary.call(sim,a,dt):place();
      ego.speed=8.2;
      const camera=gfx.fallCamera;
      camera.aspect=880/500;camera.fov=39;camera.updateProjectionMatrix();
      window.audit=async()=>({report:await sim.safety.report(sim.safety.current.episodeId),actor:sim.actorState(actor)});
      window.frame=(ticks,capture)=>{
        for(let i=0;i<ticks;i++){
          sim.actions.brake=sim.elapsed>.72?1:0;sim.step(1/60);
        }
        const injury=actor.injury;
        const target=injury?.body?.points.hipL.p;
        const hub=injury?.bicycle?.points.frontHub.p;
        const focusX=hub?(hub.x+target.x)/2:target?.x;
        const focusZ=hub?(hub.z+target.z)/2:target?.z;
        const fx=target?cx+(focusX-cx)*.78:cx, fz=target?cz+(focusZ-cz)*.78:cz;
        camera.position.set(fx+uz*8.2+ux*2,cy+4.7,fz-ux*8.2+uz*2);
        camera.lookAt(fx,cy+.65,fz);gfx.update(sim);gfx.renderer.render(gfx.scene,camera);
        return {image:capture?canvas.toDataURL('image/jpeg',.91).split(',')[1]:null,
          count:{...sim.safety.current.counts},events:sim.safety.current.events,collisions:ego.collisions,
          debug:injury?.body?{
            head:injury.body.points.head.p.toArray(),hip:target.toArray(),
            hand:injury.body.points.wristR.p.toArray(),shoulder:injury.body.points.shoulderR.p.toArray(),
            elbow:injury.body.points.elbowR.p.toArray(),
            bike:injury.bicycle?.points.frontHub.p.toArray(),grip:injury.bicycle?.points.rightGrip.p.toArray(),ground:injury.body.floor,
            sleeping:injury.body.sleeping,bikeSleeping:injury.bicycle?.sleeping
          }:null};
      };
    };
  });
  for(const kind of ['bike','pedestrian']){
    await page.evaluate(k=>window.encounter(k),kind);
    if(frames)await mkdir(path.join(frames,kind),{recursive:true});
    let result;const spans=[];
    for(let i=0;i<=96;i++){
      result=await page.evaluate(([ticks,capture])=>window.frame(ticks,capture),[i?3:0,!!frames]);
      if(result.debug){
        const {hand,shoulder}=result.debug;
        spans.push(Math.hypot(...hand.map((n,i)=>n-shoulder[i])));
      }
      if(frames)await writeFile(path.join(frames,kind,String(i).padStart(3,'0')+'.jpg'),Buffer.from(result.image,'base64'));
    }
    const {count,debug,collisions,events}=result;
    const {report,actor}=await page.evaluate(()=>window.audit());
    let separation;
    if(actor.bicycle){
      const {frontHub,rearHub}=actor.bicycle,{hipL,hipR}=actor.person.joints;
      separation=Math.hypot(...[0,2].map(i=>(frontHub[i]+rearHub[i]-hipL[i]-hipR[i])/2));
    }
    console.log(JSON.stringify({kind,count,collisions,separation,events:events.map(({type,frame})=>({type,frame})),
      elbowExcursion:spans.length?Math.max(...spans)-Math.min(...spans):null}));
    if(mode==='baseline')continue;
    assert.equal(count.contacts,1);assert.equal(count.peopleHit,1);assert.equal(count.knockdowns,1);
    assert.equal(collisions,1);assert.equal(events.length,1);
    assert.ok(debug.head[1]-debug.ground<.65,'head reaches pavement level');
    assert.ok(Math.max(...spans)-Math.min(...spans)>.012,'elbow articulates during the fall');
    assert.equal(report.events[0].personId,actor.person.id);
    assert.equal(actor.person.resting,true);
    if(kind==='bike'){
      assert.equal(actor.bicycle.id,events[0].bicycleId);
      const front=actor.bicycle.frontHub,rear=actor.bicycle.rearHub;
      assert.ok(Math.max(front[1],rear[1])-debug.ground<.24,'both wheels tip over onto the deck');
      const rest=await page.evaluate(()=>window.frame(360,false));
      assert.ok(rest.debug.bikeSleeping,'bicycle settles on the bridge');
      assert.equal(count.dismounts,1);assert.equal(events[0].type,'vehicle_cyclist_contact');
      assert.notEqual(events[0].bicycleId,events[0].riderId);
      assert.ok(separation>.7,'rider separates from the physical bicycle');
    }
  }
} finally {await browser.close();}
