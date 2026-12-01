import './app.css';
import {createIcons,Activity,SlidersHorizontal,Cable,Keyboard,MapPin,Timer,RotateCcw,Pause,Play,Sun,CloudRain,Sunset,ScanEye,Plus,Minus,Maximize,MousePointer2,Aperture,ChevronLeft,ChevronRight,Gauge,Route,Settings2,Expand,TrafficCone,CarFront,Bike,PersonStanding,Map as MapIcon,X} from 'lucide';
import {WHEEL_LOCK} from './steering.js';
import {CAMERAS} from './rig.js';
import {splashAudio} from './splash.js';
import {Graphics} from './graphics.js';
import {Simulation} from './simulation.js';
import {readRoadAnchor,recoveryPose} from './road-recovery.js';
import {loadMap} from './load-map.js';
import {compassHeading,shortStreet,streetName} from './navigation.js';
import {routeRoadLegs} from './route-legs.js';
import {renderMap} from './route-map.js';
import {Experiment,DEFAULT_SCENARIO,DT} from './experiment.js';
import {showExperiment} from './experiment-panel.js';
import {agentBridge} from './agent.js';
import {locations,ll,MPH,MILES,speedLimit} from './road-utils.js';

const workerMode=new URLSearchParams(location.search).get('worker')==='1';
const playSplash=workerMode?()=>{}:splashAudio();
let experiment,liveScenario=null,clockRate=1,measuredRate=0,rateFrame=0,rateAt=0;
let reversePressedAt=0,displayGear=null,previousSensor=null;
let lastSplash=null,lastSafetyEvent=null,wheelGrip=null;
const icons={Activity,SlidersHorizontal,Cable,Keyboard,MapPin,Timer,RotateCcw,Pause,Play,Sun,CloudRain,Sunset,ScanEye,Plus,Minus,Maximize,MousePointer2,Aperture,ChevronLeft,ChevronRight,Gauge,Route,Settings2,Expand,TrafficCone,CarFront,Bike,PersonStanding,Map:MapIcon,X};
const $=id=>document.getElementById(id), icon=name=>'<i data-lucide="'+name+'"></i>';
const iconize=()=>createIcons({icons});
iconize();
const dialog=$('dialog'),compass=document.querySelector('.compass svg'),keys=new Set();
let contactCount=0,sim,gfx,bridge,feedPage=0,modal='',toastTimer,lastMap=null,lastPulse=0,thumb=0,uiAt=0,indicator='off',prevTime=0,accumulator=0;
const feedOrder=['front-main','front-wide','left-repeater','rear','front-narrow','left-pillar','right-pillar','right-repeater'];
const weatherNames={clear:'Clear',rain:'Rain',dusk:'Dusk'};
const time=value=>[Math.floor(value/3600),Math.floor(value/60)%60,Math.floor(value)%60].map(n=>String(n).padStart(2,'0')).join(':');
function toast(text){clearTimeout(toastTimer);$('toast').textContent=text;$('toast').classList.add('show');toastTimer=setTimeout(()=>$('toast').classList.remove('show'),2200);}
function show(title,content,type){
  keys.clear();wheelGrip=null;modal=type;dialog.dataset.panel=type;$('modal-title').textContent=title;$('modal-body').innerHTML=content;
  if(!dialog.open)dialog.showModal();iconize();
}
function close(){dialog.close();}
$('close-modal').onclick=close;dialog.onclick=e=>{if(e.target===dialog)close();};dialog.addEventListener('close',()=>{modal='';});
const options=(pairs,sel)=>pairs.map(([id,name])=>new Option(name,id,id===sel,id===sel).outerHTML).join('');
const select=(label,id,pairs,value)=>'<label>'+label+'<select id="'+id+'">'+options(pairs,value)+'</select></label>';
const places=locations.map(l=>[l.id,l.label]);
function clockLocked(){return sim.lockstep||experiment.busy;}
function labPanel(){
  const config={...DEFAULT_SCENARIO,...liveScenario,seed:sim.initialSeed,origin:sim.origin.id,
    destination:liveScenario&&locations.some(l=>l.id===sim.destination.id)?sim.destination.id:'nike',quality:gfx.quality,weather:sim.weather,density:sim.density};
  showExperiment({show,select,config,locked:clockLocked(),release:()=>{
    if(experiment.busy){toast('Finishing the current step.');return;}
    experiment.release();sim.setMode('manual');liveScenario=null;close();refresh();
  },start:c=>{
    experiment.reset(c);experiment.release();sim.setMode('manual');liveScenario=c;bridge.state.profile=c;
    refresh();toast('Scenario started with seed '+c.seed);
  }});
}
function clearInputs(){
  keys.clear();wheelGrip=null;contactCount=0;lastSafetyEvent=null;indicator='off';lastMap=null;accumulator=0;lastSplash=null;
  previousSensor=null;displayGear=null;bridge?.unload();rateAt=0;rateFrame=0;measuredRate=0;if(dialog.open)close();
}
function settings(){
  if(clockLocked()){labPanel();return;}
  show('Driving settings',select('Graphics','quality',[['studio','Studio · detailed textures and shadows'],['atlas','Atlas · lightweight 3D']],gfx.quality)+select('Weather and lighting','weather',[['clear','Clear afternoon'],['rain','Rain · reduced visibility'],['dusk','Dusk']],sim.weather)+select('Traffic density','density',[['empty','Empty roads'],['quiet','Light traffic'],['city','City traffic'],['rush','Rush hour']],sim.density)+'<button class="primary" id="apply">Apply</button>','settings');
  $('apply').onclick=()=>{sim.weather=$('weather').value;if(sim.density!==$('density').value)sim.population=null;sim.density=$('density').value;gfx.configure($('quality').value,sim.weather);sim.trafficUpdate();$('weather-text').textContent=weatherNames[sim.weather];document.querySelector('.weather-chip').innerHTML=icon({clear:'sun',rain:'cloud-rain',dusk:'sunset'}[sim.weather])+'<span id="weather-text">'+weatherNames[sim.weather]+'</span>';iconize();close();};
}
const miles=m=>(m/MILES).toFixed(1)+' mi';
const minutes=s=>Math.max(1,Math.round(s/60))+' min';
let mapMode='overview',customView=null,drawnView=null,mapChoices=null;
function routes(){
  if(clockLocked()){labPanel();return;}
  const targets=sim.destination.target?[...places,[sim.destination.id,sim.destination.label]]:places;
  show('Edit trip',select('Start from','from',[['current','Current location'],...places],'current')+select('Destination','to',targets,sim.destination.id)+'<button class="primary" id="route-apply">Find routes</button>','routes');
  $('route-apply').onclick=()=>{
    const from=$('from').value,to=$('to').value;
    if(from===to){toast('Choose a different destination.');return;}
    if(from==='current')sim.setDestination(to);else reset(from,to);
    mapDialog(false);refresh();
  };
}
function renderRouteChoices(){
  const list=$('route-list');list.replaceChildren();
  for(const [i,r] of sim.choices.entries()){
    const b=document.createElement('button'),name=document.createElement('strong'),duration=document.createElement('small');
    b.type='button';b.setAttribute('aria-pressed',i===sim.selectedRoute);b.className='route-choice';
    name.textContent='Via '+r.via;duration.textContent=minutes(r.seconds)+' · '+miles(r.meters);
    b.append(name,duration);b.onclick=()=>{sim.selectRoute(i);customView=null;mapMode='overview';lastMap=null;refresh();};
    list.appendChild(b);
  }
  const details=$('road-legs'),selected=sim.choices[sim.selectedRoute];
  details.hidden=!selected;
  details.querySelector('.corridor-files').hidden=sim.origin.id!=='burnside'||sim.destination.id!=='nike';
  const items=details.querySelector('ol');items.replaceChildren();
  if(selected){
    const roads=routeRoadLegs(selected);
    details.querySelector('summary').textContent='Road itinerary · '+roads.length+' legs';
    for(const leg of roads){
      const li=document.createElement('li'),street=document.createElement('span'),length=document.createElement('small');
      street.textContent=leg.name+(leg.ref&&leg.ref!==leg.name?' · '+leg.ref:'');
      length.textContent=leg.meters<160?Math.round(leg.meters)+' m':(leg.meters/1000).toFixed(2)+' km';
      li.append(street,length);items.append(li);
    }
  }
  mapChoices=sim.routeRevision;
}
function drawWideMap(){
  if(modal!=='map')return;
  const canvas=$('wide-map');
  drawnView=renderMap(canvas,sim,mapMode,customView);
  canvas.classList.toggle('picking',mapMode==='pick');
  $('map-message').textContent=mapMode==='pick'?'Select a street to set your destination. Drag to pan or zoom in for precision.':shortStreet(streetName(sim.ego.edge))+' to '+shortStreet(sim.destination.label);
  $('route-list').hidden=mapMode==='pick'||sim.arrived;
  for(const b of document.querySelectorAll('[data-map-mode]'))b.setAttribute('aria-pressed',b.dataset.mapMode===mapMode);
  if(mapChoices!==sim.routeRevision)renderRouteChoices();
}
function mapDialog(replan=true){
  if(clockLocked()){labPanel();return;}
  if(replan&&!sim.arrived&&sim.ego.motion==='road')sim.planRoutes(true);
  mapMode='overview';customView=null;mapChoices=null;
  show('Route map','<div class="map-toolbar"><button data-map-mode="overview">Overview</button><button data-map-mode="follow">My location</button><button data-map-mode="pick">Set map destination</button></div><div class="map-frame"><canvas class="wide-map" id="wide-map" aria-label="Street map and route alternatives"></canvas><div class="map-zoom"><button id="map-in" aria-label="Zoom map in">+</button><button id="map-out" aria-label="Zoom map out">−</button></div></div><p id="map-message"></p><div id="route-list"></div><details id="road-legs"><summary>Road itinerary</summary><ol></ol><p class="corridor-files"><a href="/data/nike-corridor.md" download>Corridor report (.md)</a> · <a href="/data/nike-routes.json" download>OSM route manifest (.json)</a></p></details><div class="map-actions"><button class="tool-btn" id="change-route">Edit trip</button><button class="primary" id="resume-map">Return to drive</button></div>','map');
  const canvas=$('wide-map');let drag=null;
  function zoom(factor,dx=0,dz=0){
    const scale=Math.min(5,Math.max(.014,drawnView.scale*factor));
    customView={x:drawnView.x+dx*(1/drawnView.scale-1/scale),z:drawnView.z+dz*(1/drawnView.scale-1/scale),scale};drawWideMap();
  }
  $('map-in').onclick=()=>zoom(1.8);$('map-out').onclick=()=>zoom(1/1.8);
  canvas.onwheel=ev=>{ev.preventDefault();const r=canvas.getBoundingClientRect();zoom(ev.deltaY<0?1.4:1/1.4,ev.clientX-r.left-r.width/2,ev.clientY-r.top-r.height/2);};
  canvas.onpointerdown=ev=>{if(ev.button!==0)return;canvas.setPointerCapture(ev.pointerId);drag={x:ev.clientX,y:ev.clientY,view:drawnView};};
  canvas.onpointermove=ev=>{
    if(!drag)return;
    const dx=ev.clientX-drag.x,dy=ev.clientY-drag.y;
    if(Math.hypot(dx,dy)<4&&!drag.moved)return;
    drag.moved=true;const v=drag.view;customView={...v,x:v.x-dx/v.scale,z:v.z-dy/v.scale};drawWideMap();
  };
  canvas.onpointerup=ev=>{
    if(!drag)return;const click=!drag.moved;drag=null;
    if(mapMode!=='pick'||!click)return;
    const r=canvas.getBoundingClientRect(),v=drawnView;
    const pin=sim.net.destinationAt(v.x+(ev.clientX-r.left-r.width/2)/v.scale,v.z+(ev.clientY-r.top-r.height/2)/v.scale,Math.min(240,Math.max(15,8/v.scale)));
    if(!pin){$('map-message').textContent='No drivable street at this point. Select a road.';return;}
    sim.setDestination(pin);customView=null;mapMode='overview';lastMap=null;refresh();
  };
  canvas.onpointercancel=()=>{drag=null;};
  for(const b of document.querySelectorAll('[data-map-mode]'))b.onclick=()=>{mapMode=b.dataset.mapMode;customView=null;drawWideMap();};
  $('change-route').onclick=routes;$('resume-map').onclick=close;drawWideMap();
}
function agentDialog(){
  if(clockLocked()){labPanel();return;}
  const connected=!!bridge.state.connected;
  const modes=[['manual','Manual · wheel or keyboard'],['agent','AI · cameras only']];
  if(connected)modes.push(['instrumented','AI · cameras + instruments']);
  const http=connected?'<p>External driver endpoint</p><pre id="agent-url"></pre><button class="tool-btn" id="copy-key">Copy driver token</button>':'<p class="muted">For the local Mac driver, run <code>npm start</code> and open the operator link printed in the terminal.</p>';
  const policyPicker='<button class="tool-btn" id="choose-policy" type="button">Choose policy file (.js)</button> <a href="/brake-policy.js" download="brake-policy.js" style="color:var(--orange)">Download example braking policy</a><input hidden id="policy-file" type="file" accept=".js,text/javascript"><p id="peer-name" class="muted" role="status"></p>';
  show('AI driver',select('Driving mode','driver-mode',modes,connected&&sim.mode==='agent'&&bridge.state.instruments?'instrumented':sim.mode)+http+'<p style="margin-top:16px">Browser policies receive eight vehicle camera images.</p>'+policyPicker+'<button class="primary" id="agent-apply">Apply</button>','agent');
  const picker=$('policy-file');
  const currentPolicy=bridge.state.peer?'Loaded: '+bridge.state.peer:'No policy loaded.';
  $('peer-name').textContent=currentPolicy;
  $('choose-policy').onclick=()=>picker.click();
  picker.onchange=()=>{
    $('peer-name').textContent=picker.files.length?'Selected: '+picker.files[0].name:currentPolicy;
    if(picker.files.length){$('driver-mode').value='agent';$('driver-mode').dispatchEvent(new Event('change'));}
  };
  if(connected){
    const mode=$('driver-mode');
    mode.onchange=()=>{$('agent-url').textContent=bridge.state.local.url+(mode.value==='instrumented'?'/v1/sensors':'/v1/observation');};
    mode.onchange();
    $('copy-key').onclick=async()=>{try{await navigator.clipboard.writeText(bridge.state.local.token);toast('Driver token copied.');}catch{const p=document.createElement('pre');p.textContent=bridge.state.local.token;$('copy-key').replaceWith(p);}};
  }
  $('agent-apply').onclick=async()=>{
    const file=$('policy-file').files[0];
    const mode=$('driver-mode').value;
    if(file&&mode==='agent'){const source=await file.text();bridge.load(source,file.name);}
    if(mode!=='agent')bridge.unload();
    bridge.setInstruments(mode==='instrumented');sim.setMode(mode==='instrumented'?'agent':mode);close();refresh();
  };
}
function help(){
  const controls=[['Accelerate','W / ↑'],['Turn the steering wheel','Hold A / D or ← / →'],['Analog steering','Drag the steering wheel'],['Brake','S / ↓ / Space'],['Back up (takes over live AI), release to coast','Hold R'],['Select reverse, then accelerate','Tap R, then W / ↑'],['Select Drive','1'],['Park / Neutral when stopped','P / N'],['Turn signals','Q / E'],['Switch between overhead and vehicle views','V'],['Overhead view','B'],['Select a camera','Click a camera feed'],['Orbit / zoom','Drag / scroll']];
  show('Driving controls','<dl class="control-list">'+controls.map(([k,v])=>'<div><dt>'+k+'</dt><dd><kbd>'+v+'</kbd></dd></div>').join('')+'</dl>','help');
}
function feeds(){
  const ids=feedOrder.slice(feedPage*4,feedPage*4+4);
  $('feeds').innerHTML=ids.map((id,i)=>{
    const spec=CAMERAS.find(c=>c.id===id);
    return '<button class="feed" data-camera="'+id+'" title="Expand camera: '+spec.label+'"><div class="feed-image"><canvas width="256" height="144"></canvas><span class="feed-index">CAM '+String(CAMERAS.indexOf(spec)+1).padStart(2,'0')+'</span></div><div class="feed-foot"><strong>'+spec.label+'</strong><em>'+spec.hfov+'°</em></div></button>';
  }).join('');
  $('page-no').textContent=feedPage?'05–08 / 08':'01–04 / 08';
  for(const el of document.querySelectorAll('.feed'))el.onclick=()=>{gfx.selected=CAMERAS.find(s=>s.id===el.dataset.camera);gfx.mode='sensor';refresh();};
  thumb=0;lastPulse=0;
}
function toggleView(){gfx.mode=gfx.mode==='sensor'?'top':'sensor';refresh();}
function topView(){gfx.mode='top';refresh();}
function reset(origin=sim.origin.id,destination=sim.destination.id){
  if(clockLocked()){labPanel();return;}
  if(liveScenario&&origin===liveScenario.origin&&destination===liveScenario.destination){
    experiment.reset(liveScenario);experiment.release();bridge.state.profile=liveScenario;
  }else{clearInputs();liveScenario=null;bridge.state.profile=null;sim.reset(origin,destination);}
  sim.setMode('manual');gfx.mode='top';sim.paused=false;refresh();
}
function guidance(){
  if(sim.arrived)return ['⚑','You have arrived'];
  if(sim.disabled)return ['·','Drive ended'];
  if(sim.ego.motion!=='road')return ['↑','Return to a road for directions'];
  if(sim.offRouteSince!=null)return ['↻','Finding a route from here'];
  if(!sim.reachable)return ['·','No connected route'];
  const turn=sim.nextTurn();
  if(!turn)return ['↑','Continue on '+shortStreet(streetName(sim.ego.edge))];
  const distance=turn.distance>=161?miles(turn.distance):Math.max(0,Math.round(turn.distance*3.28084/10)*10)+' ft';
  const signs={arrive:'⚑',uturn:'↶',left:'↰',right:'↱','keep-left':'↖','keep-right':'↗',exit:'↗'};
  const verb={arrive:'Arrive',uturn:'Make a U-turn',left:'Turn left',right:'Turn right','keep-left':'Keep left','keep-right':'Keep right',exit:'Take exit'};
  return [signs[turn.side],verb[turn.side]+' in '+distance+(turn.side==='arrive'?'':' · '+turn.street)];
}
function refresh(){
  if(!sim)return;
  $('tick-number').textContent='Frame '+sim.frame.toLocaleString()+(clockRate!==1&&!sim.lockstep?' · '+measuredRate.toFixed(1)+'× actual':'');
  const e=sim.ego,deg=Math.round(e.roadWheel*180/Math.PI);
  if(displayGear!==e.gear){
    if(e.gear==='R'&&gfx.mode==='sensor'&&gfx.selected.id!=='rear'){
      previousSensor=gfx.selected;gfx.selected=CAMERAS.find(c=>c.id==='rear');
    }else if(e.gear!=='R'&&previousSensor){
      if(gfx.mode==='sensor'&&gfx.selected.id==='rear')gfx.selected=previousSensor;
      previousSensor=null;
    }
    displayGear=e.gear;
  }
  const wheel=Math.round(e.wheelDeg),counts=sim.safety.current.counts,incident=sim.safety.lastEgoEvent;
  $('wheel-degrees').textContent=wheel+'°';$('wheel-input').setAttribute('aria-valuenow',wheel);
  $('wheel-input').setAttribute('aria-disabled',String(sim.mode!=='manual'||sim.disabled||sim.paused));
  $('dismounts').textContent=counts.dismounts;
  $('people-hit').textContent=counts.peopleHit;$('knockdowns').textContent=counts.knockdowns;$('fatalities').textContent=counts.fatalities;
  const outcomes={stumble:'Stumbled',fallen:'Knocked down',fatal:'Fatality'};
  $('contact-status').textContent=incident?(incident.dismounted?'Rider separated':outcomes[incident.outcome])+' · '+incident.personId+' · '+time(incident.time):'No road user contacts this drive.';
  $('weather-text').textContent=weatherNames[sim.weather];$('one-tick').disabled=!sim.paused||clockLocked()||atLimit();
  $('clock-rate').disabled=clockLocked();$('clock').textContent=time(sim.elapsed);$('speed').textContent=Math.round(Math.abs(e.speed)*MPH);
  $('limit').textContent=e.motion==='road'?speedLimit(e.edge.road):'—';$('steer').textContent=deg+'°';$('throttle').textContent=Math.round(e.throttle*100)+'%';$('brake').textContent=Math.round(e.brake*100)+'%';
  $('throttle-bar').style.width=e.throttle*100+'%';$('brake-bar').style.width=e.brake*100+'%';$('steer-bar').style.left=(e.steer<0?50+e.steer*50:50)+'%';$('steer-bar').style.width=Math.abs(e.steer)*50+'%';
  const manualRecovery=sim.mode==='manual'&&!clockLocked()&&!liveScenario;
  $('recover').hidden=!manualRecovery||sim.disabled;
  $('recover').disabled=e.motion==='airborne'||Math.abs(e.speed)>.3;
  $('restart-nearby').hidden=!manualRecovery;
  $('gear-label').textContent=sim.pendingGear?'Braking for '+sim.pendingGear:'Gear';
  for(const [id,gear] of [['drive-shortcut','D'],['reverse-shortcut','R']]){
    const b=$(id);b.disabled=clockLocked()||sim.disabled||sim.paused||(gear==='D'&&sim.mode!=='manual');
    if(gear==='R'){
      const label=sim.mode==='agent'&&!clockLocked()?'Take over & reverse':'Hold to reverse';
      const span=b.querySelector('span');if(span.textContent!==label)span.textContent=label;
    }
    b.setAttribute('aria-pressed',String(e.gear===gear));b.classList.toggle('shift-pending',sim.pendingGear===gear);
  }
  for(const b of $('gears').children){b.classList.toggle('on',e.gear===b.textContent);b.setAttribute('aria-pressed',e.gear===b.textContent);}
  const motion={offroad:'Off-road',airborne:'Airborne',sinking:'Sinking',wrecked:'Drive ended'}[e.motion];
  $('motion-chip').hidden=!motion;$('motion-chip').textContent=e.motion==='airborne'?'Airborne · '+Math.max(0,Math.round(sim.fall.from-e.y))+' m drop':motion||'';
  $('street').textContent=sim.splash?sim.splash.name:e.motion==='offroad'?'Off-road terrain':e.edge.road.name||'Unnamed road';
  const screen=$('wreck-screen');
  if(sim.failure && screen.hidden){
    keys.clear();$('wreck-cause').textContent=sim.failure.reason;screen.hidden=false;
    screen.parentElement.classList.add('wrecked');$('restart-drive').focus({preventScroll:true});
  }else if(!sim.failure && !screen.hidden){
    screen.hidden=true;screen.parentElement.classList.remove('wrecked');$('scene').focus({preventScroll:true});
  }
  const [lon,lat]=ll(e.x,e.z);$('coordinates').textContent=lat.toFixed(4)+'° N   '+Math.abs(lon).toFixed(4)+'° W';
  $('live-text').textContent=sim.failure?'ENDED':sim.lockstep?'TRAINER':atLimit()?'TIME LIMIT':sim.paused?'PAUSED':'LIVE';document.querySelector('.dot').style.background=sim.paused?'#ddae69':'';
  $('view-chip').textContent=gfx.mode==='orbit'?'Orbit view':gfx.mode==='top'?'Overhead view':gfx.selected.label;
  for(const el of document.querySelectorAll('.feed'))el.classList.toggle('picked',gfx.mode==='sensor'&&el.dataset.camera===gfx.selected.id);
  $('mode-tag').textContent=sim.mode==='manual'?'MANUAL':'AI DRIVER';
  $('actors').textContent=sim.actors.length;$('cars').textContent=sim.actors.filter(a=>['car','van','bus'].includes(a.kind)).length;$('bikes').textContent=sim.actors.filter(a=>a.kind==='bike').length;$('peds').textContent=sim.actors.filter(a=>a.kind==='pedestrian').length;
  const current=shortStreet($('street').textContent),destination=shortStreet(sim.destination.label);
  $('origin').textContent=current+' · '+compassHeading(e.yaw);$('destination').textContent=destination;
  const onRoute=sim.reachable&&sim.offRouteSince==null&&e.motion==='road';
  $('remaining').textContent=sim.arrived?'Arrived':onRoute?minutes(sim.remainingSeconds())+' · '+miles(sim.remaining()):'—';
  const [symbol,instruction]=guidance();
  $('turn-symbol').textContent=symbol;$('next-turn').textContent=instruction;$('hud-destination').textContent='To '+destination;
  $('compare-routes').textContent=sim.choices.length>1?'Compare routes ('+sim.choices.length+')':'View route';
  const size=$('map').getBoundingClientRect();
  const mapKey=[sim.routeRevision,e.x.toFixed(1),e.z.toFixed(1),e.yaw.toFixed(2),Math.floor(sim.elapsed*4),sim.arrived,size.width,size.height].join('/');
  if(lastMap!==mapKey){renderMap($('map'),sim);if(modal==='map')drawWideMap();lastMap=mapKey;}
  $('engine-status').textContent='WebGL 2  /  '+(gfx.quality==='studio'?'Studio':'Atlas');
  const pauseLabel=sim.paused?'Resume':'Pause';if($('pause').textContent!==pauseLabel){$('pause').innerHTML=icon(sim.paused?'play':'pause')+'<span>'+pauseLabel+'</span>';iconize();}
}
function attach(){
  attachWheel();
  $('export-safety').onclick=async()=>{
    const button=$('export-safety');button.disabled=true;
    try{
      sim.safety.checkpoint(sim.frame,sim.elapsed);
      const report=await sim.safety.export(),file=new Blob([JSON.stringify(report,null,2)],{type:'application/json'});
      const url=URL.createObjectURL(file),a=document.createElement('a');a.href=url;a.download='westward-road-user-incidents.json';a.click();
      setTimeout(()=>URL.revokeObjectURL(url),1000);
    }catch{toast('Incident export failed. Try again.');}finally{button.disabled=false;}
  };
  $('help').onclick=help;$('nav-live').onclick=()=>{$('scene').focus();topView();};$('nav-settings').onclick=settings;$('nav-experiment').onclick=labPanel;$('nav-agent').onclick=agentDialog;
  $('recover').onclick=()=>{
    if(clockLocked()||liveScenario)return;
    if(!sim.recoverVehicle()){toast('No clear lane nearby yet.');return;}
    keys.clear();wheelGrip=null;indicator='off';lastMap=null;refresh();toast('Back in a clear lane.');
  };
  $('restart-nearby').onclick=()=>{
    if(clockLocked()||liveScenario||sim.mode!=='manual'||!sim.disabled)return;
    const spot=recoveryPose(sim,sim.ego);
    if(!spot){toast('No clear lane nearby yet.');return;}
    clearInputs();sim.reset(sim.origin.id,sim.destination,sim.initialSeed,{start:spot});
    sim.paused=false;gfx.mode='top';refresh();
  };
  $('restart-drive').onclick=()=>reset();
  $('reset').onclick=()=>{reset();toast('Session restarted at the starting point.');};
  $('clock-rate').onchange=()=>{clockRate=Number($('clock-rate').value);accumulator=0;};
  $('pause').onclick=()=>{
    if(clockLocked()){labPanel();return;}
    if(atLimit()){toast('Episode limit reached. Restart the drive to continue.');return;}
    keys.clear();sim.paused=!sim.paused;accumulator=0;refresh();
  };
  $('one-tick').onclick=()=>{
    if(!sim.paused||clockLocked()||atLimit())return;
    sim.paused=false;if(sim.mode==='manual')controls();sim.step(DT);sim.paused=true;refresh();
  };
  $('prev').onclick=$('next').onclick=()=>{feedPage=1-feedPage;feeds();refresh();};
  $('route-edit').onclick=routes;$('map-open').onclick=$('compare-routes').onclick=$('nav-guidance').onclick=()=>mapDialog();$('view').onclick=toggleView;$('top-view').onclick=topView;
  $('plus').onclick=()=>{gfx.zoomView(.75);refresh();};
  $('minus').onclick=()=>{gfx.zoomView(1/.75);refresh();};
  $('fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.querySelector('.world').requestFullscreen();}catch{toast('Fullscreen is unavailable in this browser.');}};
  function shift(gear){
    if(clockLocked()||sim.disabled||sim.paused)return;
    if(gear==='R'&&sim.mode==='agent'){
      bridge.unload();sim.setMode('manual');toast('Manual control. Reverse selected.');
    }
    if(sim.mode!=='manual')return;
    if(!sim.setGear(gear))toast('Stop the vehicle before shifting gear.');
    refresh();
  }
  $('drive-shortcut').onclick=()=>shift('D');
  const reverse=$('reverse-shortcut');
  reverse.onpointerdown=ev=>{
    if(ev.button!==0||!ev.isPrimary||reverse.disabled)return;
    ev.preventDefault();reverse.setPointerCapture(ev.pointerId);
    keys.add('HoldReverse');reversePressedAt=performance.now();shift('R');
  };
  reverse.onlostpointercapture=()=>keys.delete('HoldReverse');
  reverse.onclick=ev=>{if(ev.detail===0)shift('R');};
  for(const gear of ['P','R','N','D']){
    const b=document.createElement('button');b.textContent=gear;b.title='Gear '+gear;b.onclick=()=>shift(gear);$('gears').appendChild(b);
  }
  document.addEventListener('keydown',ev=>{
    if(dialog.open||ev.metaKey||ev.ctrlKey||ev.altKey)return;
    if(sim.disabled){
      if(sim.failure&&ev.code==='Enter'&&!ev.repeat){ev.preventDefault();reset();}
      return;
    }
    if(['ArrowUp','ArrowDown','ArrowRight','ArrowLeft','Space'].includes(ev.code))ev.preventDefault();
    if(ev.code==='KeyB'&&!ev.repeat){topView();return;}
    if(ev.code==='KeyV'&&!ev.repeat){toggleView();return;}
    if(ev.code==='KeyR'&&!ev.repeat&&!clockLocked()&&!sim.paused){
      ev.preventDefault();reversePressedAt=performance.now();keys.add(ev.code);shift('R');return;
    }
    if(sim.mode!=='manual')return;
    keys.add(ev.code);if(ev.repeat)return;
    if(['KeyQ','KeyE'].includes(ev.code)){const side=ev.code==='KeyQ'?'left':'right';indicator=indicator===side?'off':side;toast(indicator==='off'?'Turn signals off':side==='left'?'Left turn signal':'Right turn signal');}
    if(ev.code==='Digit1')shift('D');
    if(['KeyP','KeyN'].includes(ev.code))shift(ev.code[3]);
  });
  document.addEventListener('keyup',ev=>keys.delete(ev.code));window.addEventListener('blur',()=>{keys.clear();wheelGrip=null;});
  for(const b of document.querySelectorAll('[data-key]')){
    b.onpointerdown=ev=>{ev.preventDefault();b.setPointerCapture(ev.pointerId);keys.add(b.dataset.key);};b.onlostpointercapture=()=>keys.delete(b.dataset.key);
  }
  gfx.attachOrbit($('scene'));new ResizeObserver(()=>{gfx.resize();lastMap=null;}).observe($('scene'));
}
function attachWheel(){
  const el=$('wheel-input');
  const angle=ev=>{
    const r=el.getBoundingClientRect();
    return Math.atan2(ev.clientY-r.top-r.height/2,ev.clientX-r.left-r.width/2);
  };
  const active=()=>sim.mode==='manual'&&!sim.disabled&&!sim.paused;
  el.onpointerdown=ev=>{
    if(!active()||wheelGrip||ev.button!==0)return;
    ev.preventDefault();el.focus({preventScroll:true});el.setPointerCapture(ev.pointerId);
    wheelGrip={id:ev.pointerId,last:angle(ev),target:sim.ego.wheelDeg};
  };
  el.onpointermove=ev=>{
    if(!wheelGrip||wheelGrip.id!==ev.pointerId)return;
    const current=angle(ev),delta=current-wheelGrip.last;
    wheelGrip.target=Math.max(-WHEEL_LOCK,Math.min(WHEEL_LOCK,wheelGrip.target+Math.atan2(Math.sin(delta),Math.cos(delta))*180/Math.PI));
    wheelGrip.last=current;
  };
  el.onlostpointercapture=()=>{wheelGrip=null;};
  el.onkeydown=ev=>{if(active()&&ev.code==='Home'){ev.preventDefault();keys.add('Home');}};
}
function controls(){
  const has=(...codes)=>codes.some(k=>keys.has(k));
  const steering=wheelGrip?{steer:wheelGrip.target/WHEEL_LOCK}:has('Home')?{steer:0}:{steerKeys:+has('KeyD','ArrowRight')-+has('KeyA','ArrowLeft')};
  const reverse=(sim.pendingGear||sim.ego.gear)==='R'&&has('KeyR','HoldReverse')&&performance.now()-reversePressedAt>=220;
  sim.actions={...steering,throttle:+(has('KeyW','ArrowUp')||reverse),brake:+has('KeyS','ArrowDown','Space'),indicator};
}
function atLimit(){return liveScenario&&sim.frame>=liveScenario.maxTicks;}
function loop(now){
  const elapsed=prevTime?Math.min(.20,(now-prevTime)/1000):0;prevTime=now;
  if(!rateAt){rateAt=now;rateFrame=sim.frame;}
  if(now-rateAt>=600){measuredRate=(sim.frame-rateFrame)*DT*1000/(now-rateAt);rateAt=now;rateFrame=sim.frame;}
  if(sim.mode==='manual'&&!sim.disabled)controls();
  if(!clockLocked()&&!sim.paused){
    accumulator=Math.min(.8,accumulator+elapsed*clockRate);
    const deadline=performance.now()+10;
    while(accumulator>=DT&&performance.now()<deadline){
      sim.step(DT);accumulator-=DT;
      if(atLimit()){sim.paused=true;accumulator=0;break;}
    }
  }else accumulator=0;
  if(experiment.busy){requestAnimationFrame(loop);return;}
  if(sim.splash!==lastSplash){lastSplash=sim.splash;if(lastSplash)playSplash(lastSplash.strength);}
  $('wheel-input').firstElementChild.style.transform='rotate('+sim.ego.wheelDeg+'deg)';
  gfx.update(sim);const [u,v]=gfx.draw(sim);
  const north=gfx.mode==='orbit'?gfx.azimuth:sim.ego.yaw-Math.PI-(gfx.mode==='sensor'?gfx.selected.yaw*Math.PI/180:0);
  compass.style.transform='rotate('+north+'rad)';
  const marker=$('ego-mark');marker.hidden=gfx.mode==='sensor'||Boolean(sim.splash&&sim.ego.y+1.4<sim.splash.y);marker.style.left=(u*100)+'%';marker.style.top=(v*100)+'%';
  if(!sim.lockstep && (now-lastPulse>180 || (thumb<4&&!sim.frame))){
    const el=$('feeds').children[thumb%4];
    if(el){const output=el.querySelector('canvas');output.getContext('2d').drawImage(gfx.capture(el.dataset.camera,256,144),0,0);}
    thumb++;lastPulse=now;
  }
  if(now-uiAt>160){
    const incident=sim.safety.lastEgoEvent;
    if(incident&&incident!==lastSafetyEvent){toast((incident.bicycleId?'Cyclist':'Pedestrian')+' contact · '+({stumble:'stumbled',fallen:'knocked down',fatal:'fatality'}[incident.outcome]));}
    else if(!sim.failure&&sim.ego.collisions>contactCount)toast(sim.ego.gear==='D'&&sim.mode==='manual'?'Vehicle impact. Hold R to back up.':'Vehicle impact.');
    lastSafetyEvent=incident;
    contactCount=sim.ego.collisions;refresh();uiAt=now;
  }
  requestAnimationFrame(loop);
}
async function start(){
  const {data,net,walking}=await loadMap();
  $('load-step').textContent='Preparing vehicle sensors and the 3D scene';await new Promise(r=>setTimeout(r,0));
  gfx=new Graphics($('scene'),data,workerMode?'atlas':'studio');sim=new Simulation(data,gfx.city,net,walking,{
    ephemeral:workerMode,roadAnchor:workerMode?null:readRoadAnchor(net,new URLSearchParams(location.search))});
  experiment=new Experiment(sim,gfx,()=>{clearInputs();liveScenario=null;});
  bridge=agentBridge(sim,gfx,toast,experiment);feeds();attach();refresh();
  $('loading').hidden=true;
  if(!workerMode){gfx.update(sim);gfx.draw(sim);requestAnimationFrame(loop);}
}
start().catch(e=>{console.error(e);$('loading').querySelector('strong').textContent='The simulator could not start';$('load-step').textContent=e.message;$('loading').querySelector('.loader').hidden=true;});
