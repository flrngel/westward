import {instruments} from './driver-instruments.js';
import {CAMERAS} from './rig.js';
export function agentBridge(sim,gfx,onMode,experiment){
  const telemetry=()=>{
    const e=sim.ego;
    return {frame:sim.frame,time:sim.elapsed,speedMps:e.speed,steer:e.steer,steeringWheelDeg:e.wheelDeg,frontWheelDeg:e.roadWheel*180/Math.PI,yawRateRadS:e.yawRate,throttle:e.throttle,brake:e.brake,gear:e.gear,indicator:e.indicator,odometerM:e.odometer,damage:e.damage,disabled:sim.disabled};
  };
  function observe(ids,compact=false,width=640){
    const cameras={};
    for(const id of ids){
      const small=compact && id!=='front-main';
      cameras[id]=gfx.capture(id,small?320:width,small?180:width*9/16).toDataURL('image/jpeg',.83);
    }
    return {episodeId:sim.safety.current.episodeId,frame:sim.frame,time:sim.elapsed,cameras};
  }
  const state={local:null,peer:null,connected:false,instruments:false};
  let lastSample=null;
  function setInstruments(enabled){state.instruments=enabled;lastSample=null;}
  function sensorFrame(compact){
    if(!state.instruments || sim.mode!=='agent')throw Error('Select AI · cameras + instruments in the operator console');
    if(sim.paused)throw Error('Simulation paused');
    const started=performance.now(),frame=observe(CAMERAS.map(c=>c.id),compact);
    lastSample={id:crypto.randomUUID(),started,generation:sim.generation,routeRevision:sim.routeRevision};
    return {...frame,...instruments(sim,telemetry()),sampleId:lastSample.id};
  }
  // This endpoint exists only on the authenticated operator listener.
  const local=/^(127\.0\.0\.1|localhost)$/.test(location.hostname);
  let socket,retry,closed=false;
  async function connect(){
    if(!local)return;
    try{
      const r=await fetch('/operator/connection',{headers:{Accept:'application/json'}});
      if(!r.ok||!r.headers.get('Content-Type')?.includes('application/json'))return;
      state.local=await r.json();socket=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/operator/socket');
      socket.onopen=()=>state.connected=true;
      socket.onclose=e=>{state.connected=false;if(!closed&&e.reason!=='New operator renderer')retry=setTimeout(connect,1500);};
      socket.onmessage=async({data})=>{
        const msg=JSON.parse(data);let value;
        try{
          if(msg.type==='experiment:reset'||msg.type==='experiment:step')value=await experiment.handle(msg.type.slice(11),msg.value);
          else if(sim.lockstep&&['control','sensors','npc:intent'].includes(msg.type))throw Error('Trainer owns the experiment clock');
          else if(msg.type==='observe')value=observe(msg.value);
          else if(msg.type==='sensors')value=sensorFrame(msg.value===true);
          else if(msg.type==='telemetry')value=telemetry();
          else if(msg.type==='training'){
            const id=msg.value.episode||sim.safety.current.episodeId;
            value=await sim.safety.report(id,msg.value.after);
            if(id===sim.safety.current.episodeId){value.frame=sim.frame;value.time=sim.elapsed;}
          }else if(msg.type==='control'){
            if(sim.mode!=='agent')throw Error('Select AI driving in the operator console');
            if(sim.paused)throw Error('Simulation paused');
            if(state.instruments || msg.value.sampleId!==undefined){
              if(!state.instruments || !lastSample || lastSample.id!==msg.value.sampleId || lastSample.generation!==sim.generation ||
                lastSample.routeRevision!==sim.routeRevision||performance.now()-lastSample.started>800)throw Error('Stale sensor frame');
              lastSample=null;
            }
            sim.command(msg.value);value={accepted:true,frame:sim.frame};
          }else if(msg.type==='npc:list')value=sim.actors.map(a=>sim.actorState(a));
          else if(msg.type==='npc:intent'){
            const a=sim.actors.find(a=>a.id===msg.value.id);if(!a)throw Error('Unknown actor');
            sim.applyIntent(a,msg.value);value=sim.actorState(a);
          }else throw Error('Unknown operation');
          socket.send(JSON.stringify({id:msg.id,value}));
        }catch(e){socket.send(JSON.stringify({id:msg.id,error:e.message}));}
      };
    }catch{/* The browser-local simulator works without the optional HTTP bridge. */}
  }
  connect();
  // A script policy lives inside an opaque-origin frame with a dedicated worker. Only
  // mounted camera images cross the message port. The host never evaluates policy code.
  let frame,port,waiting=false,timer,instance=0;
  function unload(){setInstruments(false);instance++;clearInterval(timer);frame?.remove();port?.close();frame=null;port=null;waiting=false;state.peer=null;}
  function load(source,name){
    unload();const epoch=instance;frame=document.createElement('iframe');frame.hidden=true;frame.sandbox='allow-scripts';
    const html=`<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' blob:; worker-src blob:; connect-src 'none'"><script>
      onmessage=e=>{const port=e.ports[0];if(!port)return;const blob=new Blob([e.data],{type:'text/javascript'});const url=URL.createObjectURL(blob);const w=new Worker(url);URL.revokeObjectURL(url);w.onmessage=ev=>port.postMessage(ev.data);w.onerror=()=>port.postMessage({error:'Policy runtime error'});port.onmessage=ev=>w.postMessage(ev.data);port.start();port.postMessage({ready:true})}
    <\/script>`;
    frame.srcdoc=html;
    frame.onload=()=>{
      if(instance!==epoch)return;
      const channel=new MessageChannel();port=channel.port1;state.peer=name;
      port.onmessage=({data})=>{
        if(instance!==epoch||!data)return;
        if(data.error){unload();sim.setMode('manual');onMode('Policy failed. Manual control restored.');return;}
        if(data.ready){waiting=false;return;}
        if(!waiting||sim.disabled||sim.mode!=='agent')return;waiting=false;
        if(!['throttle','brake','steer'].every(k=>Number.isFinite(data[k])))return;
        sim.command({throttle:data.throttle,brake:data.brake,steer:data.steer,gear:['D','R','N','P'].includes(data.gear)?data.gear:undefined,indicator:['left','right','hazard'].includes(data.indicator)?data.indicator:'off',holdMs:800});
      };
      frame.contentWindow.postMessage(source,'*',[channel.port2]);
      timer=setInterval(()=>{
        if(!port||waiting||sim.disabled||sim.paused||sim.mode!=='agent')return;
        waiting=true;const profile=state.profile;port.postMessage(observe(profile?.cameras??CAMERAS.map(c=>c.id),false,profile?.width??640));
      },400);
    };
    document.body.appendChild(frame);
  }
  window.addEventListener('pagehide',()=>{closed=true;clearTimeout(retry);socket?.close();unload();},{once:true});
  return {state,load,unload,setInstruments};
}
