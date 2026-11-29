import {clamp} from './road-utils.js';
import {shortStreet} from './navigation.js';

const caches=new WeakMap(),features=new WeakMap();
const bounds=points=>{
  let left=Infinity,right=-Infinity,top=Infinity,bottom=-Infinity;
  for(const [x,z] of points){left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,z);bottom=Math.max(bottom,z);}
  return {left,right,top,bottom};
};
function layer(data){
  if(!features.has(data))features.set(data,{
    roads:data.roads.map(road=>({road,...bounds(road.p)})),
    areas:data.areas.filter(a=>a.kind!=='parking').map(area=>({area,...bounds(area.p)}))
  });
  return features.get(data);
}
function viewport(sim,mode,w,h){
  const e=sim.ego;
  if(mode==='follow')return {x:e.x,z:e.z,scale:Math.min(w/320,h/195)};
  const points=[[e.x,e.z],[sim.goal.x,sim.goal.z]];
  if(mode==='pick'){
    const t=sim.data.terrain;
    points.push([t.x,t.z],[t.x+(t.w-1)*t.step,t.z+(t.h-1)*t.step]);
  }else for(const [i,choice] of sim.choices.entries()){
    const from=i===sim.selectedRoute?sim.routeIndex:0;
    for(let j=from+1;j<choice.edges.length;j++)points.push([choice.edges[j].a.x,choice.edges[j].a.z]);
  }
  const b=bounds(points);
  return {x:(b.left+b.right)/2,z:(b.top+b.bottom)/2,
    scale:Math.max(.001,Math.min((w-54)/Math.max(120,b.right-b.left),(h-58)/Math.max(100,b.bottom-b.top)))};
}
function baseLayer(canvas,sim,v,w,h,dpr,follow){
  const pad=54,cache=caches.get(canvas);
  if(cache&&cache.scale===v.scale&&cache.w===w&&cache.h===h&&cache.dpr===dpr&&
    Math.abs(cache.x-v.x)*v.scale<pad-2&&Math.abs(cache.z-v.z)*v.scale<pad-2)return cache;
  const cw=w+2*pad,ch=h+2*pad,buffer=document.createElement('canvas');
  buffer.width=Math.ceil(cw*dpr);buffer.height=Math.ceil(ch*dpr);
  const c=buffer.getContext('2d');c.scale(dpr,dpr);
  const X=x=>(x-v.x)*v.scale+cw/2,Z=z=>(z-v.z)*v.scale+ch/2;
  const visible=b=>X(b.left)<cw&&X(b.right)>0&&Z(b.top)<ch&&Z(b.bottom)>0;
  const path=points=>points.forEach(([x,z],i)=>i?c.lineTo(X(x),Z(z)):c.moveTo(X(x),Z(z)));
  const {roads,areas}=layer(sim.data);
  c.fillStyle='#202824';c.fillRect(0,0,cw,ch);
  for(const b of areas){
    if(!visible(b))continue;
    const a=b.area;c.fillStyle=a.kind==='water'?'#344f59':'#2c3d31';c.beginPath();path(a.p);c.closePath();
    for(const hole of a.holes||[]){path(hole);c.closePath();}c.fill('evenodd');
  }
  c.lineCap='round';c.lineJoin='round';
  const labels=new Map();
  for(const b of roads){
    if(!visible(b)||(!follow&&b.road.kind==='service'))continue;
    const r=b.road,major=/motorway|trunk|primary/.test(r.kind);
    c.strokeStyle=major?'#66716a':follow?'#535f58':'#414c46';
    c.lineWidth=follow?Math.max(1.3,Math.min(7,(r.segments[0]?.base.half??3)*1.65*v.scale)):major?1.5:.7;
    c.beginPath();path(r.p);c.stroke();
    if(follow&&r.name){
      for(let i=1;i<r.p.length;i++){
        const [ax,az]=r.p[i-1],[bx,bz]=r.p[i],x=X((ax+bx)/2),y=Z((az+bz)/2),len=Math.hypot(bx-ax,bz-az);
        if(x<18||x>cw-18||y<12||y>ch-12||len<(labels.get(r.name)?.len||0))continue;
        labels.set(r.name,{x,y,len});
      }
    }
  }
  const used=[];c.font='500 10px system-ui';c.textAlign='center';c.lineWidth=3;c.strokeStyle='#27302c';c.fillStyle='#d2d9d2';
  for(const [name,p] of [...labels].sort((a,b)=>b[1].len-a[1].len)){
    const label=shortStreet(name),width=c.measureText(label).width;
    if(used.some(q=>Math.abs(q.x-p.x)<(q.width+width)/2+9&&Math.abs(q.y-p.y)<20))continue;
    c.strokeText(label,p.x,p.y);c.fillText(label,p.x,p.y);used.push({...p,width});
  }
  const result={...v,buffer,w,h,dpr,pad};caches.set(canvas,result);return result;
}
export function renderMap(canvas,sim,mode='follow',customView=null){
  const w=Math.max(1,canvas.clientWidth),h=Math.max(1,canvas.clientHeight),dpr=Math.min(devicePixelRatio||1,2);
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
  const c=canvas.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);
  const v=customView||viewport(sim,mode,w,h),X=x=>(x-v.x)*v.scale+w/2,Z=z=>(z-v.z)*v.scale+h/2;
  const base=baseLayer(canvas,sim,v,w,h,dpr,mode==='follow'||v.scale>.45);
  c.drawImage(base.buffer,(base.x-v.x)*v.scale-base.pad,(base.z-v.z)*v.scale-base.pad,base.w+base.pad*2,base.h+base.pad*2);
  c.lineCap='round';c.lineJoin='round';
  function drawRoute(choice,selected){
    if(!choice||sim.arrived)return;
    const edges=choice.edges,start=selected?sim.routeIndex:0,first=edges[start];
    const following=first===sim.ego.edge&&sim.ego.motion==='road';
    const t=following?sim.ego.t:(start?0:choice.startT);
    c.beginPath();c.moveTo(X(first.a.x+first.dx*t),Z(first.a.z+first.dz*t));
    for(let j=start;j<edges.length-1;j++)c.lineTo(X(edges[j].b.x),Z(edges[j].b.z));
    const last=edges.at(-1);c.lineTo(X(last.a.x+last.dx*choice.endT),Z(last.a.z+last.dz*choice.endT));
    c.lineWidth=selected?6:4;c.strokeStyle='#202823';c.stroke();
    c.lineWidth=selected?3.5:2.3;c.strokeStyle=selected?'#ff9d62':'#8daba9';c.stroke();
  }
  if(mode==='overview')sim.choices.forEach((r,i)=>{if(i!==sim.selectedRoute)drawRoute(r,false);});
  drawRoute(sim.choices[sim.selectedRoute],true);
  function tag(label,x,y){
    c.font='600 11px system-ui';
    const width=Math.min(w-8,c.measureText(label).width+12),left=clamp(x-width/2,4,w-width-4),top=clamp(y,4,h-21);
    c.fillStyle='#1a211ef2';c.fillRect(left,top,width,17);c.fillStyle='#eff3e9';c.textAlign='center';c.fillText(label,left+width/2,top+12,width-8);
  }
  const ex=X(sim.ego.x),ez=Z(sim.ego.z),gx=X(sim.goal.x),gz=Z(sim.goal.z);
  if(gx>-8&&gx<w+8&&gz>-12&&gz<h+12){
    c.save();c.translate(gx,gz);c.strokeStyle='#12201a';c.lineWidth=4;c.beginPath();c.moveTo(0,0);c.lineTo(0,-15);c.stroke();
    c.strokeStyle='#fff2c8';c.lineWidth=2;c.stroke();c.fillStyle='#ffcd74';c.fillRect(1,-15,11,7);c.fillStyle='#46392d';c.fillRect(1,-15,4,3.5);c.fillRect(5,-11.5,4,3.5);c.restore();
    if(mode!=='follow')tag(shortStreet(sim.destination.label),gx,gz-35);
  }
  c.save();c.translate(ex,ez);c.rotate(Math.PI-sim.ego.yaw);
  c.beginPath();c.moveTo(0,-8.5);c.lineTo(6.8,6.8);c.lineTo(0,4.4);c.lineTo(-6.8,6.8);c.closePath();
  c.lineWidth=2;c.strokeStyle='#f4faf5';c.fillStyle='#2699ca';c.stroke();c.fill();c.restore();
  if(mode!=='follow')tag('You',ex,ez+9);
  return v;
}
