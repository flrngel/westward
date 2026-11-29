// The operator owns the renderer. Only the second listener is handed to an external driver.
import http from 'node:http';
import {readFile,stat} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {randomBytes,timingSafeEqual} from 'node:crypto';
import {WebSocketServer,WebSocket} from 'ws';
import {spec} from '../src/experiment-spec.js';
import {CAMERAS} from '../src/rig.js';
const root=fileURLToPath(new URL('../dist/',import.meta.url));
try{await stat(path.join(root,'index.html'));}catch{console.error('Build the simulator with npm run build first.');process.exit(1);}
const opPort=Number(process.env.OPERATOR_PORT||4173),agentPort=Number(process.env.AGENT_PORT||4174);
const opHost='127.0.0.1',agentHost=process.env.AGENT_HOST||opHost;
const secret=()=>randomBytes(24).toString('hex');
const operator=process.env.WESTWARD_OPERATOR_TOKEN||secret(),driver=process.env.WESTWARD_AGENT_TOKEN||secret(),session=secret();
if(operator===driver)throw Error('Use distinct operator and agent tokens.');
const equal=(x,y)=>typeof x==='string'&&Buffer.byteLength(x)===Buffer.byteLength(y)&&timingSafeEqual(Buffer.from(x),Buffer.from(y));
const auth=(req,key)=>equal(req.headers.authorization?.replace(/^Bearer /,''),key);
const opAuth=req=>auth(req,operator)||req.headers.cookie?.split('; ').some(x=>x.startsWith('ww_session=')&&equal(x.slice(11),session));
const json=(res,status,body)=>{res.writeHead(status,{'Content-Type':'application/json','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});res.end(JSON.stringify(body));};
const body=async req=>{let s='';for await(const chunk of req){s+=chunk;if(s.length>8192)throw Error('Body too large');}return JSON.parse(s||'{}');};
const pending=new Map();let renderer=null;let sequence=0;
function requestHost(type,value,timeout=12000){
  if(!renderer||renderer.readyState!==WebSocket.OPEN) return Promise.reject(Error('Open the operator simulator first'));
  if(pending.size>=4)return Promise.reject(Error('Renderer busy'));
  const id=++sequence;
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>{pending.delete(id);reject(Error('Renderer timed out'));},timeout);
    pending.set(id,{resolve,reject,timer});renderer.send(JSON.stringify({id,type,value}));
  });
}
const sockets=new WebSocketServer({noServer:true,maxPayload:12*1024*1024});
sockets.on('connection',ws=>{
  if(renderer)renderer.close(1000,'New operator renderer');renderer=ws;
  ws.on('error',()=>{});
  ws.on('message',payload=>{let msg;try{msg=JSON.parse(payload);}catch{return;}const entry=pending.get(msg.id);
    if(!entry||ws!==renderer)return;clearTimeout(entry.timer);pending.delete(msg.id);if(msg.error)entry.reject(Error(msg.error));else entry.resolve(msg.value);
  });
  ws.on('close',()=>{if(ws===renderer){renderer=null;for(const p of pending.values()){clearTimeout(p.timer);p.reject(Error('Renderer disconnected'));}pending.clear();}});
});
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript','.css':'text/css','.svg':'image/svg+xml','.gz':'application/gzip','.md':'text/plain; charset=utf-8','.woff2':'font/woff2','.webp':'image/webp'};
const operatorServer=http.createServer(async(req,res)=>{
  try{
    const url=new URL(req.url,'http://localhost');
    if(url.pathname==='/launch'&&equal(url.searchParams.get('key'),operator)){
      res.writeHead(303,{'Set-Cookie':'ww_session='+session+'; Path=/; HttpOnly; SameSite=Strict','Location':'/','Referrer-Policy':'no-referrer','Cache-Control':'no-store'});return res.end();
    }
    if(!opAuth(req))return json(res,401,{error:'Use the operator link printed by npm start.'});
    if(req.method==='GET'&&url.pathname==='/operator/experiment/spec')return json(res,200,spec);
    if(req.method==='POST'&&['/operator/experiment/reset','/operator/experiment/step'].includes(url.pathname)){
      const input=await body(req);
      try{return json(res,200,await requestHost('experiment:'+url.pathname.split('/').at(-1),input,60000));}
      catch(error){
        const unavailable=/Renderer (timed out|disconnected|busy)|Open the operator simulator|Experiment busy/i.test(error.message);
        return json(res,unavailable?503:409,{error:error.message});
      }
    }
    if(url.pathname==='/operator/ready')return json(res,200,{ready:renderer?.readyState===WebSocket.OPEN});
    if(url.pathname==='/operator/connection')return json(res,200,{url:'http://'+agentHost+':'+agentPort,token:driver});
    if(url.pathname==='/operator/training'&&req.method==='GET'){
      const after=Number(url.searchParams.get('after')||0),episode=url.searchParams.get('episode');
      if(!Number.isSafeInteger(after)||after<0||after>Number.MAX_SAFE_INTEGER-250)return json(res,400,{error:'Invalid event cursor'});
      return json(res,200,await requestHost('training',{episode,after}));
    }
    if(url.pathname==='/operator/actors'&&req.method==='GET')return json(res,200,await requestHost('npc:list'));
    if(url.pathname==='/operator/intent'&&req.method==='POST')return json(res,200,await requestHost('npc:intent',await body(req)));
    if(req.method!=='GET')return json(res,404,{error:'Unknown operator endpoint'});
    const filename=path.resolve(root,'.'+decodeURIComponent(url.pathname==='/'?'/index.html':url.pathname));
    if(!filename.startsWith(root.endsWith('/')?root:root+'/'))return json(res,404,{error:'Not found'});
    const data=await readFile(filename);
    res.writeHead(200,{'Content-Type':types[path.extname(filename)]||'application/octet-stream','Referrer-Policy':'no-referrer','Cache-Control':'private, no-cache','X-Content-Type-Options':'nosniff'});res.end(data);
  }catch(e){json(res,e.code==='ENOENT'?404:400,{error:e.code==='ENOENT'?'Not found':e.message});}
});
operatorServer.on('upgrade',(req,socket,head)=>{
  const origin='http://'+opHost+':'+opPort;
  if(req.url!=='/operator/socket'||req.headers.origin!==origin||!opAuth(req))return socket.destroy();
  sockets.handleUpgrade(req,socket,head,ws=>sockets.emit('connection',ws));
});
const ids=CAMERAS.map(s=>s.id);
const agentServer=http.createServer(async(req,res)=>{
  if(!auth(req,driver))return json(res,401,{error:'Agent bearer token required'});
  const url=new URL(req.url,'http://localhost');
  try{
    if(req.method==='GET'&&url.pathname==='/v1/cameras')return json(res,200,{cameras:CAMERAS});
    if(req.method==='GET'&&url.pathname==='/v1/observation'){
      const wanted=url.searchParams.has('cameras')?url.searchParams.get('cameras').split(','):ids;
      if(!wanted.length||wanted.length>8||wanted.some(id=>!ids.includes(id))||new Set(wanted).size!==wanted.length)return json(res,400,{error:'Unknown or duplicate vehicle camera'});
      const result=await requestHost('observe',wanted);
      return json(res,200,{episodeId:result.episodeId,frame:result.frame,time:result.time,cameras:Object.fromEntries(wanted.map(id=>[id,result.cameras[id]]))});
    }
    if(req.method==='GET'&&url.pathname==='/v1/sensors')return json(res,200,await requestHost('sensors',url.searchParams.get('profile')==='compact'));
    if(req.method==='GET'&&url.pathname==='/v1/telemetry'){
      const t=await requestHost('telemetry');
      return json(res,200,Object.fromEntries(['frame','time','speedMps','steer','steeringWheelDeg','frontWheelDeg','yawRateRadS','throttle','brake','gear','indicator','odometerM','damage','disabled'].map(k=>[k,t[k]])));
    }
    if(req.method==='POST'&&url.pathname==='/v1/control'){
      const c=await body(req);
      if(!c||typeof c!=='object'||Array.isArray(c)||!['throttle','brake','steer'].every(k=>Number.isFinite(c[k])&&c[k]>=(k==='steer'?-1:0)&&c[k]<=1)
        ||Object.keys(c).some(k=>!['throttle','brake','steer','gear','indicator','holdMs','sampleId'].includes(k))
        ||(c.gear!==undefined&&!['P','R','N','D'].includes(c.gear))||(c.indicator!==undefined&&!['off','left','right','hazard'].includes(c.indicator))
        ||(c.sampleId!==undefined&&(typeof c.sampleId!=='string'||c.sampleId.length!==36))
        ||(c.holdMs!==undefined&&(!Number.isFinite(c.holdMs)||c.holdMs<100||c.holdMs>2000)))return json(res,400,{error:'Invalid vehicle controls'});
      const r=await requestHost('control',c);return json(res,200,{accepted:r.accepted,frame:r.frame});
    }
    return json(res,404,{error:'Unknown driver endpoint'});
  }catch(e){json(res,e instanceof SyntaxError?400:409,{error:e.message});}
});
await Promise.all([[operatorServer,opPort,opHost],[agentServer,agentPort,agentHost]].map(([server,port,host])=>new Promise((ok,fail)=>server.once('error',fail).listen(port,host,ok))));
console.log('Operator: http://'+opHost+':'+opPort+'/launch?key='+operator);
console.log('Agent: http://'+agentHost+':'+agentPort+' (the operator can copy the driver token from the AI driver panel)');
