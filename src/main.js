import './app.css';
import {createIcons,Activity,SlidersHorizontal,Cable,Keyboard,MapPin,Timer,RotateCcw,Pause,Play,Sun,CloudRain,Sunset,ScanEye,Plus,Minus,Maximize,MousePointer2,Aperture,ChevronLeft,ChevronRight,Gauge,Route,Settings2,Expand,TrafficCone,CarFront,Bike,PersonStanding,Map as MapIcon,X} from 'lucide';
import {CAMERAS} from './rig.js';
import {Graphics} from './graphics.js';
import {Simulation} from './simulation.js';
import {Network} from './network.js';
import {WalkingNetwork} from './walking.js';
import {renderMap} from './route-map.js';
import {agentBridge} from './agent.js';
import {locations,ll,MPH,MILES,speedLimit} from './road-utils.js';

const icons={Activity,SlidersHorizontal,Cable,Keyboard,MapPin,Timer,RotateCcw,Pause,Play,Sun,CloudRain,Sunset,ScanEye,Plus,Minus,Maximize,MousePointer2,Aperture,ChevronLeft,ChevronRight,Gauge,Route,Settings2,Expand,TrafficCone,CarFront,Bike,PersonStanding,Map:MapIcon,X};
const $=id=>document.getElementById(id), icon=name=>'<i data-lucide="'+name+'"></i>';
const iconize=()=>createIcons({icons});
iconize();
const dialog=$('dialog'),keys=new Set();
let contactCount=0,sim,gfx,bridge,feedPage=0,modal='',toastTimer,lastMap=null,lastPulse=0,thumb=0,uiAt=0,indicator='off',prevTime=0,accumulator=0;
const feedOrder=['front-main','front-wide','left-repeater','rear','front-narrow','left-pillar','right-pillar','right-repeater'];
const weatherNames={clear:'맑음',rain:'비',dusk:'해질녘'};
const time=value=>[Math.floor(value/3600),Math.floor(value/60)%60,Math.floor(value)%60].map(n=>String(n).padStart(2,'0')).join(':');
function toast(text){clearTimeout(toastTimer);$('toast').textContent=text;$('toast').classList.add('show');toastTimer=setTimeout(()=>$('toast').classList.remove('show'),2200);}
function show(title,content,type){
  keys.clear();modal=type;$('modal-title').textContent=title;$('modal-body').innerHTML=content;
  if(!dialog.open)dialog.showModal();iconize();
}
function close(){dialog.close();}
$('close-modal').onclick=close;dialog.onclick=e=>{if(e.target===dialog)close();};dialog.addEventListener('close',()=>{modal='';});
const options=(pairs,sel)=>pairs.map(([id,name])=>'<option value="'+id+'" '+(id===sel?'selected':'')+'>'+name+'</option>').join('');
const select=(label,id,pairs,value)=>'<label>'+label+'<select id="'+id+'">'+options(pairs,value)+'</select></label>';
const places=locations.map(l=>[l.id,l.label]);
function settings(){
  show('주행 환경',select('렌더링','quality',[['studio','Studio · 입체 질감과 그림자'],['atlas','Atlas · 저사양 3D']],gfx.quality)+select('날씨와 빛','weather',[['clear','맑은 오후'],['rain','비 · 낮은 가시거리'],['dusk','해질녘']],sim.weather)+select('교통량','density',[['quiet','한산함'],['city','일반 도심'],['rush','혼잡 시간대']],sim.density)+'<button class="primary" id="apply">적용</button>','settings');
  $('apply').onclick=()=>{sim.weather=$('weather').value;sim.density=$('density').value;gfx.configure($('quality').value,sim.weather);sim.trafficUpdate();$('weather-text').textContent=weatherNames[sim.weather];document.querySelector('.weather-chip').innerHTML=icon({clear:'sun',rain:'cloud-rain',dusk:'sunset'}[sim.weather])+'<span id="weather-text">'+weatherNames[sim.weather]+'</span>';iconize();close();};
}
function routes(){
  show('주행 경로',select('출발 위치','from',places,sim.origin.id)+select('목적지','to',places,sim.destination.id)+'<p class="muted">출발 위치를 바꾸면 선택한 도로에서 새 세션을 시작합니다.</p><button class="primary" id="route-apply">경로 적용</button>','routes');
  $('route-apply').onclick=()=>{
    if($('from').value===$('to').value){toast('서로 다른 두 장소를 선택하세요');return;}
    if($('from').value!==sim.origin.id){reset($('from').value,$('to').value);}
    else sim.setDestination($('to').value);
    lastMap=null;close();refresh();
  };
}
function mapDialog(){
  show('경로 지도','<canvas class="wide-map" id="wide-map"></canvas><p></p><strong>'+sim.origin.label+' → '+sim.destination.label+'</strong><div class="modal-actions"><button class="primary" id="change-route">경로 변경</button></div>','map');
  renderMap($('wide-map'),sim);$('change-route').onclick=routes;
}
function agentDialog(){
  const connected=!!bridge.state.connected;
  const http=connected?'<p>외부 드라이버가 차량 영상과 제어 API에 접근할 주소입니다.</p><pre id="agent-url"></pre><button class="tool-btn" id="copy-key">드라이버 토큰 복사</button>':'<p class="muted">외부 Python/HTTP 드라이버는 저장소에서 <code>npm start</code>로 연결합니다. 이 브라우저에서는 JavaScript 정책을 불러올 수 있습니다.</p>';
  show('AI 드라이버',select('운전 권한','driver-mode',[['manual','수동 · 키보드'],['agent','AI · 카메라 전용']],sim.mode)+http+'<p style="margin-top:16px">브라우저 정책은 차량 카메라 JPEG 8장을 받아 조향·가속·제동을 반환합니다.</p><label>정책 파일 (.js) · <a href="/brake-policy.js" download="brake-policy.js" style="color:var(--orange)">정차 예제 다운로드</a><input id="policy-file" type="file" accept=".js,text/javascript" style="display:block;margin-top:6px;max-width:100%"></label><p id="peer-name" class="muted"></p><button class="primary" id="agent-apply">적용</button>','agent');
  $('peer-name').textContent=bridge.state.peer||'로드된 브라우저 정책 없음';
  if(connected){
    $('agent-url').textContent=bridge.state.local.url+'/v1/observation';
    $('copy-key').onclick=async()=>{try{await navigator.clipboard.writeText(bridge.state.local.token);toast('드라이버 토큰을 복사했습니다');}catch{const p=document.createElement('pre');p.textContent=bridge.state.local.token;$('copy-key').replaceWith(p);}};
  }
  $('agent-apply').onclick=async()=>{
    const file=$('policy-file').files[0];
    if(file){const source=await file.text();bridge.load(source,file.name);$('driver-mode').value='agent';}
    const mode=$('driver-mode').value;sim.setMode(mode);if(mode==='manual')bridge.unload();close();refresh();
  };
}
function help(){
  const controls=[['가속','W / ↑'],['조향','A · D / ← · →'],['브레이크','S / ↓ / Space'],['기어 (정차 시)','P · R · N · 1 (D)'],['방향지시등','Q / E'],['관찰자 ↔ 차량 카메라','V'],['수직 조감도','B'],['카메라 선택','화면 아래 피드 클릭'],['관찰자 회전 / 확대','드래그 / 스크롤']];
  show('운전 조작법','<dl class="control-list">'+controls.map(([k,v])=>'<div><dt>'+k+'</dt><dd><kbd>'+v+'</kbd></dd></div>').join('')+'</dl>','help');
}
function feeds(){
  const ids=feedOrder.slice(feedPage*4,feedPage*4+4);
  $('feeds').innerHTML=ids.map((id,i)=>{
    const spec=CAMERAS.find(c=>c.id===id);
    return '<button class="feed" data-camera="'+id+'" title="'+spec.label+' 확대"><div class="feed-image"><canvas width="256" height="144"></canvas><span class="feed-index">CAM '+String(CAMERAS.indexOf(spec)+1).padStart(2,'0')+'</span></div><div class="feed-foot"><strong>'+spec.label+'</strong><em>'+spec.hfov+'°</em></div></button>';
  }).join('');
  $('page-no').textContent=feedPage?'05–08 / 08':'01–04 / 08';
  for(const el of document.querySelectorAll('.feed'))el.onclick=()=>{gfx.selected=CAMERAS.find(s=>s.id===el.dataset.camera);gfx.mode='sensor';refresh();};
  thumb=0;lastPulse=0;
}
function toggleView(){gfx.mode=gfx.mode==='sensor'?'top':'sensor';refresh();}
function topView(){gfx.mode='top';refresh();}
function reset(origin=sim.origin.id,destination=sim.destination.id){
  keys.clear();indicator='off';sim.reset(origin,destination);sim.setMode('manual');bridge.unload();gfx.mode='top';lastMap=null;sim.paused=false;refresh();
}
function refresh(){
  if(!sim)return;
  const e=sim.ego,deg=Math.round(e.steer*(.57/(1+.022*Math.abs(e.speed)))*180/Math.PI);
  $('clock').textContent=time(sim.elapsed);$('speed').textContent=Math.round(Math.abs(e.speed)*MPH);
  $('limit').textContent=speedLimit(e.edge.road);$('steer').textContent=deg+'°';$('throttle').textContent=Math.round(e.throttle*100)+'%';$('brake').textContent=Math.round(e.brake*100)+'%';
  $('throttle-bar').style.width=e.throttle*100+'%';$('brake-bar').style.width=e.brake*100+'%';$('steer-bar').style.left=(e.steer<0?50+e.steer*50:50)+'%';$('steer-bar').style.width=Math.abs(e.steer)*50+'%';
  for(const b of $('gears').children){b.classList.toggle('on',e.gear===b.textContent);b.setAttribute('aria-pressed',e.gear===b.textContent);}
  $('street').textContent=e.edge.road.name||'이름 없는 도로';
  const [lon,lat]=ll(e.x,e.z);$('coordinates').textContent=lat.toFixed(4)+'° N   '+Math.abs(lon).toFixed(4)+'° W';
  $('live-text').textContent=sim.paused?'PAUSED':'LIVE';document.querySelector('.dot').style.background=sim.paused?'#ddae69':'';
  $('view-chip').textContent=gfx.mode==='orbit'?'관찰자 시점':gfx.mode==='top'?'수직 조감도':gfx.selected.label;
  document.querySelector('.compass svg').style.transform='rotate('+((gfx.mode==='top'?0:gfx.mode==='orbit'?-gfx.azimuth:-e.yaw+Math.PI+gfx.selected.yaw*Math.PI/180)*180/Math.PI)+'deg)';
  for(const el of document.querySelectorAll('.feed'))el.classList.toggle('picked',gfx.mode==='sensor'&&el.dataset.camera===gfx.selected.id);
  $('mode-tag').textContent=sim.mode==='manual'?'MANUAL':'AI DRIVER';
  $('actors').textContent=sim.actors.length;$('cars').textContent=sim.actors.filter(a=>['car','van','bus'].includes(a.kind)).length;$('bikes').textContent=sim.actors.filter(a=>a.kind==='bike').length;$('peds').textContent=sim.actors.filter(a=>a.kind==='pedestrian').length;
  $('origin').textContent=sim.origin.label;$('destination').textContent=sim.destination.label;$('remaining').textContent=sim.arrived?'도착':sim.reachable?(sim.remaining()/MILES).toFixed(1)+' mi':'경로 없음';
  const turn=sim.nextTurn();
  $('next-turn').textContent=turn?(turn.distance>=161? (turn.distance/MILES).toFixed(1)+' mi':Math.max(0,Math.round(turn.distance*3.28084/10)*10)+' ft')+' 후 '+turn.side+(turn.street?' · '+turn.street:''):'';
  const mapKey=sim.generation+':'+sim.destination.id+':'+Math.floor(e.odometer/100)+':'+$('map').clientWidth;
  if(lastMap!==mapKey){renderMap($('map'),sim);lastMap=mapKey;}
  $('engine-status').textContent='WebGL 2  /  '+(gfx.quality==='studio'?'Studio':'Atlas');
  const pauseLabel=sim.paused?'계속 주행':'일시정지';if($('pause').textContent!==pauseLabel){$('pause').innerHTML=icon(sim.paused?'play':'pause')+'<span>'+pauseLabel+'</span>';iconize();}
}
function attach(){
  $('help').onclick=help;$('nav-live').onclick=()=>{$('scene').focus();topView();};$('nav-settings').onclick=settings;$('nav-agent').onclick=agentDialog;
  $('reset').onclick=()=>{reset();toast('출발 위치에서 다시 시작합니다');};
  $('pause').onclick=()=>{keys.clear();sim.paused=!sim.paused;refresh();};
  $('prev').onclick=$('next').onclick=()=>{feedPage=1-feedPage;feeds();refresh();};
  $('route-edit').onclick=routes;$('map-open').onclick=mapDialog;$('view').onclick=toggleView;$('top-view').onclick=topView;
  $('plus').onclick=()=>{gfx.zoomView(.75);refresh();};
  $('minus').onclick=()=>{gfx.zoomView(1/.75);refresh();};
  $('fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.querySelector('.world').requestFullscreen();}catch{toast('이 브라우저에서 전체화면을 열 수 없습니다');}};
  for(const gear of ['P','R','N','D']){
    const b=document.createElement('button');b.textContent=gear;b.title='기어 '+gear;b.onclick=()=>{if(sim.mode!=='manual')return;sim.setGear(gear);if(sim.ego.gear!==gear)toast('정차 후 기어를 변경하세요');refresh();};$('gears').appendChild(b);
  }
  document.addEventListener('keydown',ev=>{
    if(dialog.open||ev.metaKey||ev.ctrlKey||ev.altKey)return;
    if(['ArrowUp','ArrowDown','ArrowRight','ArrowLeft','Space'].includes(ev.code))ev.preventDefault();
    if(ev.code==='KeyB'&&!ev.repeat){topView();return;}
    if(ev.code==='KeyV'&&!ev.repeat){toggleView();return;}
    if(sim.mode!=='manual')return;
    keys.add(ev.code);if(ev.repeat)return;
    if(['KeyQ','KeyE'].includes(ev.code)){const side=ev.code==='KeyQ'?'left':'right';indicator=indicator===side?'off':side;toast(indicator==='off'?'방향지시등 꺼짐':side==='left'?'좌측 방향지시등':'우측 방향지시등');}
    if(ev.code==='Digit1')sim.setGear('D');if(['KeyP','KeyR','KeyN'].includes(ev.code))sim.setGear(ev.code[3]);
  });
  document.addEventListener('keyup',ev=>keys.delete(ev.code));window.addEventListener('blur',()=>keys.clear());
  for(const b of document.querySelectorAll('[data-key]')){
    b.onpointerdown=ev=>{ev.preventDefault();b.setPointerCapture(ev.pointerId);keys.add(b.dataset.key);};b.onlostpointercapture=()=>keys.delete(b.dataset.key);
  }
  gfx.attachOrbit($('scene'));new ResizeObserver(()=>{gfx.resize();lastMap=null;}).observe($('scene'));
}
function controls(){
  const has=(...codes)=>codes.some(k=>keys.has(k));
  sim.actions={steer:+has('KeyD','ArrowRight')-+has('KeyA','ArrowLeft'),throttle:+has('KeyW','ArrowUp'),brake:+has('KeyS','ArrowDown','Space'),indicator};
}
function loop(now){
  const elapsed=prevTime?Math.min(.20,(now-prevTime)/1000):0;prevTime=now;
  if(sim.mode==='manual')controls();accumulator+=elapsed;
  while(accumulator>=1/60){sim.step(1/60);accumulator-=1/60;}
  gfx.update(sim);const [u,v]=gfx.draw(sim);
  const marker=$('ego-mark');marker.hidden=gfx.mode==='sensor';marker.style.left=(u*100)+'%';marker.style.top=(v*100)+'%';
  if(now-lastPulse>180 || (thumb<4&&!sim.frame)){
    const el=$('feeds').children[thumb%4];
    if(el){const output=el.querySelector('canvas');output.getContext('2d').drawImage(gfx.capture(el.dataset.camera,256,144),0,0);}
    thumb++;lastPulse=now;
  }
  if(now-uiAt>160){
    if(sim.ego.collisions>contactCount)toast('접촉 감지 · 차량이 정지했습니다');
    contactCount=sim.ego.collisions;refresh();uiAt=now;
  }
  requestAnimationFrame(loop);
}
async function readMap(name){
  const response=await fetch('/data/'+name+'.json.gz');
  if(!response.ok)throw Error('지도 다운로드 실패 ('+response.status+')');
  const raw=new Uint8Array(await response.arrayBuffer());
  return raw[0]===31&&raw[1]===139?await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).json():JSON.parse(new TextDecoder().decode(raw));
}
async function start(){
  const [data,footways]=await Promise.all([readMap('portland'),readMap('crossings')]);
  const net=new Network(data),walking=new WalkingNetwork(data,footways,net);
  data.markedCrossings=walking.markings;data.walkableSegments=walking.pavement;
  $('load-step').textContent='차량 센서와 3D 장면 준비';await new Promise(r=>setTimeout(r,0));
  gfx=new Graphics($('scene'),data);sim=new Simulation(data,gfx.city,net,walking);bridge=agentBridge(sim,gfx,toast);feeds();attach();refresh();
  gfx.update(sim);gfx.draw(sim);$('loading').hidden=true;requestAnimationFrame(loop);
}
start().catch(e=>{console.error(e);$('loading').querySelector('strong').textContent='시뮬레이터를 시작할 수 없습니다';$('load-step').textContent=e.message;$('loading').querySelector('.loader').hidden=true;});
