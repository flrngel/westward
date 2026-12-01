import {loadMap} from '/src/load-map.js';
import {Graphics} from '/src/graphics.js';
import {Simulation} from '/src/simulation.js';
import {renderMap} from '/src/route-map.js';
import {shortStreet,streetName} from '/src/navigation.js';
import {CAMERAS} from '/src/rig.js';
import {install,ahead} from './driver.js';
import {commute} from './traffic.js';

const width=1600,height=900,deg=180/Math.PI;
const views=[
  ['front-main',0,0,1280,720],['front-wide',1280,0,320,180],
  ['front-narrow',1280,180,320,180],['rear',1280,360,320,180],
  ['left-repeater',0,720,320,180],['left-pillar',320,720,320,180],
  ['right-pillar',640,720,320,180],['right-repeater',960,720,320,180]
].map(([id,x,y,w,h])=>({camera:CAMERAS.find(c=>c.id===id),x,y,w,h}));

export async function run(){
  const {data,net,walking}=await loadMap();
  const g=new Graphics(document.querySelector('canvas'),data,'studio');
  const s=new Simulation(data,g.city,net,walking,{ephemeral:true});
  s.reset('burnside','nike',8421);install(s,2);commute(s);s.lockstep=true;s.setMode('agent');
  const trafficStep=s.driveVehicle.bind(s);
  s.driveVehicle=dt=>{
    const e=s.ego,left=s.choices[s.selectedRoute].lengths[s.routeIndex]-e.t*e.edge.length;
    if(left<125){
      const stopSpeed=s.arrived?0:Math.sqrt(2*1.45*Math.max(1,left-8));
      e.intent={pace:Math.min(1,stopSpeed/((Number(e.edge.road.speedMph)||35)*.44704*e.cruiseRatio))};
    }
    trafficStep(dt);
  };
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
  function snapshot(){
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
    g.renderer.setScissorTest(false);c.drawImage(g.canvas,0,0);
    const cars=ahead(s),speed=e.speed*2.23693629,miles=e.odometer/1609.344;
    const street=shortStreet(streetName(e.edge));
    const decision=finished()?'Arrived at Nike WHQ':s.remaining()<90?'Approaching entrance':
      e.merge?'Changing lanes':speed<.34?'Waiting for clearance':e.brake?'Braking':
      e.indicator==='left'?'Turning left':e.indicator==='right'?'Turning right':
      e.cruise<e.desired*.78&&cars.length?'Following traffic':'Cruising';
    c.strokeStyle='#25312e';c.lineWidth=2;
    for(const {camera,x,y,w,h} of views){
      c.strokeRect(x+1,y+1,w-2,h-2);
      const primary=camera.id==='front-main',name=camera.label.toUpperCase();
      const font=primary?17:14;c.font='650 '+font+'px system-ui';
      const tag=Math.ceil(c.measureText(name).width)+22;
      card(x+10,y+10,primary?tag+47:tag,primary?32:26);
      text(name,x+20,y+(primary?32:29),font,ink,650);
      if(primary)text('16×',x+tag+15,y+32,16,mint,650);
    }
    card(18,607,405,94);text('RULE-BASED DRIVER',33,629,14,muted,650);
    text(Math.round(speed)+' mph',33,661,26);text(decision,154,660,19,mint);
    text(s.arrived?'Bowerman Drive entrance':street,33,685,17);
    renderMap(nav,s,'follow',null,{width:316,height:152});
    c.fillStyle=dark;c.fillRect(1280,540,320,360);
    c.drawImage(nav,1282,542,316,152);
    text('TO  NIKE WORLD HEADQUARTERS',1292,713,13,muted,650);
    text('BURNSIDE BRIDGE → NIKE WHQ',1298,750,14,mint,650);
    text(miles.toFixed(2)+' mi',1298,790,26);text(clock(s.elapsed),1465,790,24);
    text('DISTANCE',1298,811,12,muted);text('SIM TIME',1465,811,12,muted);
    text(signed(-e.pitch*deg),1298,855,24);text(signed(e.roll*deg),1465,855,24);
    text('PITCH  /  NOSE UP +',1298,878,12,muted);text('BANK  /  LEFT UP +',1465,878,12,muted);
    return {jpeg:film.toDataURL('image/jpeg',.89).split(',')[1],info:{
      frame:s.frame,simSeconds:s.elapsed,miles,speedMph:speed,street,decision,
      noseUpDeg:-e.pitch*deg,leftUpDeg:e.roll*deg,ahead:cars.length,
      distanceToGoalM:Math.hypot(e.x-s.goal.x,e.z-s.goal.z),arrived:finished()
    }};
  }
  return {snapshot,advance(){
    for(let n=0;n<40&&!finished();n++)s.step(1/60);
    return snapshot();
  }};
}
