import {clamp,locations} from './road-utils.js';
import {shortStreet} from './navigation.js';
import {junctionHull,sectionPoint} from './road-profile.js';
import {routePoint,routeStations} from './route-geometry.js';
import {inRing} from './city-buildings.js';

const caches=new WeakMap(),features=new WeakMap();
const bounds=points=>{
  let left=Infinity,right=-Infinity,top=Infinity,bottom=-Infinity;
  for(const [x,z] of points){left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,z);bottom=Math.max(bottom,z);}
  return {left,right,top,bottom};
};
const CELL=400;
function indexFeatures(entries){
  const cells=new Map(),broad=[];
  for(const entry of entries){
    const x0=Math.floor(entry.left/CELL),x1=Math.floor(entry.right/CELL);
    const z0=Math.floor(entry.top/CELL),z1=Math.floor(entry.bottom/CELL);
    // Keep region-size polygons once. Index short roads and blocks locally.
    if((x1-x0+1)*(z1-z0+1)>64){broad.push(entry);continue;}
    for(let x=x0;x<=x1;x++)for(let z=z0;z<=z1;z++){
      const key=x+','+z;
      if(!cells.has(key))cells.set(key,[]);
      cells.get(key).push(entry);
    }
  }
  return (view,w,h)=>{
    const x0=Math.floor((view.x-w/2/view.scale)/CELL),x1=Math.floor((view.x+w/2/view.scale)/CELL);
    const z0=Math.floor((view.z-h/2/view.scale)/CELL),z1=Math.floor((view.z+h/2/view.scale)/CELL);
    if((x1-x0+1)*(z1-z0+1)>64)return entries;
    const local=new Set(broad);
    for(let x=x0;x<=x1;x++)for(let z=z0;z<=z1;z++)for(const e of cells.get(x+','+z)||[])local.add(e);
    return [...local].sort((a,b)=>a.order-b.order);
  };
}
function layer(data){
  if(!features.has(data))features.set(data,{
    roads:indexFeatures(data.roads.map((road,order)=>({road,order,...bounds(road.p)}))),
    buildings:indexFeatures(data.buildings.map((b,order)=>({ring:b.p,order,...bounds(b.p)}))),
    areas:indexFeatures(data.areas.filter(a=>a.kind!=='parking').map((area,order)=>({area,order,...bounds(area.p)})))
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
  if(cache&&cache.follow===follow&&cache.scale===v.scale&&cache.w===w&&cache.h===h&&cache.dpr===dpr&&
    Math.abs(cache.x-v.x)*v.scale<pad-2&&Math.abs(cache.z-v.z)*v.scale<pad-2)return cache;
  const cw=w+2*pad,ch=h+2*pad,buffer=document.createElement('canvas');
  buffer.width=Math.ceil(cw*dpr);buffer.height=Math.ceil(ch*dpr);
  const c=buffer.getContext('2d');c.scale(dpr,dpr);
  const X=x=>(x-v.x)*v.scale+cw/2,Z=z=>(z-v.z)*v.scale+ch/2;
  const visible=b=>X(b.left)<cw&&X(b.right)>0&&Z(b.top)<ch&&Z(b.bottom)>0;
  const path=points=>points.forEach(([x,z],i)=>i?c.lineTo(X(x),Z(z)):c.moveTo(X(x),Z(z)));
  const {roads,areas,buildings}=layer(sim.data);
  c.fillStyle='#202824';c.fillRect(0,0,cw,ch);
  const waterLabels=[];
  for(const b of areas(v,cw,ch)){
    if(!visible(b))continue;
    const a=b.area;c.fillStyle=a.kind==='water'?'#2d586a':'#304434';c.beginPath();path(a.p);c.closePath();
    for(const hole of a.holes||[]){path(hole);c.closePath();}c.fill('evenodd');
    if(a.kind==='water'&&a.name){
      const x=clamp(v.x,(b.left+b.right)/2-(b.right-b.left)*.38,(b.left+b.right)/2+(b.right-b.left)*.38);
      const z=clamp(v.z-ch*.2/v.scale,b.top,b.bottom);
      if(inRing(x,z,a.p)&&!(a.holes||[]).some(hole=>inRing(x,z,hole)))
        waterLabels.push({label:a.name,x:X(x),y:Z(z),water:true});
    }
  }
  if(follow){
    c.fillStyle='#39443f';c.beginPath();
    for(const b of buildings(v,cw,ch))if(visible(b)){path(b.ring);c.closePath();}
    c.fill();
  }
  c.lineCap='round';c.lineJoin='round';
  const labels=new Map();
  for(const b of roads(v,cw,ch)){
    if(!visible(b)||(!follow&&b.road.kind==='service'))continue;
    const r=b.road,major=/motorway|trunk|primary/.test(r.kind);
    if(!follow&&v.scale<.12&&!major&&!/secondary|tertiary/.test(r.kind))continue;
    c.strokeStyle=major?'#66716a':follow?'#535f58':'#414c46';
    c.lineWidth=follow?Math.max(1.3,Math.min(7,(r.segments[0]?.base.half??3)*1.65*v.scale)):major?1.5:.7;
    if(follow){
      // Street width, tapers and divided bridge mouths use the 3D cross sections.
      c.beginPath();
      for(const s of r.segments){
        if(!s)continue;
        const half=s.base.half;
        if(Math.min(X(s.a[0]),X(s.b[0]))>cw+half*v.scale||Math.max(X(s.a[0]),X(s.b[0]))< -half*v.scale||
           Math.min(Z(s.a[1]),Z(s.b[1]))>ch+half*v.scale||Math.max(Z(s.a[1]),Z(s.b[1]))< -half*v.scale)continue;
        const left=s.cuts.map(t=>sectionPoint(s,t,-half)),right=s.cuts.map(t=>sectionPoint(s,t,half)).reverse();
        path([...left,...right]);c.closePath();
        for(const j of s.junctions||[])if(j?.owner.s===s){path(junctionHull(j));c.closePath();}
      }
      c.fillStyle=c.strokeStyle;c.fill();
    }else{c.beginPath();path(r.p);c.stroke();}
    if((follow||major)&&r.name){
      for(let i=1;i<r.p.length;i++){
        const [ax,az]=r.p[i-1],[bx,bz]=r.p[i],x=X((ax+bx)/2),y=Z((az+bz)/2),len=Math.hypot(bx-ax,bz-az);
        if(x<18||x>cw-18||y<12||y>ch-12||len<(labels.get(r.name)?.len||0))continue;
        labels.set(r.name,{x,y,len});
      }
    }
  }
  const names=[...waterLabels];
  if(!follow){
    for(const place of locations){
      if(place.id==='nike'||place.id==='burnside')continue;
      names.push({label:place.district,x:X(place.point[0]),y:Z(place.point[1]),place:true});
    }
  }
  for(const [name,p] of [...labels].sort((a,b)=>b[1].len-a[1].len)){
    names.push({label:shortStreet(name),x:p.x,y:p.y-5});
  }
  const result={...v,buffer,w,h,dpr,pad,follow,names};caches.set(canvas,result);return result;
}
export function renderMap(canvas,sim,mode='follow',customView=null,size=null){
  const w=Math.max(1,size?.width??canvas.clientWidth),h=Math.max(1,size?.height??canvas.clientHeight);
  const dpr=size?1:Math.min(devicePixelRatio||1,2);
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
  const c=canvas.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);
  const v=customView||viewport(sim,mode,w,h),X=x=>(x-v.x)*v.scale+w/2,Z=z=>(z-v.z)*v.scale+h/2;
  const base=baseLayer(canvas,sim,v,w,h,dpr,mode==='follow'||v.scale>.45);
  const bx=(base.x-v.x)*v.scale-base.pad,by=(base.z-v.z)*v.scale-base.pad;
  c.drawImage(base.buffer,bx,by,base.w+base.pad*2,base.h+base.pad*2);
  const used=[];
  c.lineCap='round';c.lineJoin='round';
  function drawRoute(choice,selected){
    if(!choice||sim.arrived)return;
    const edges=choice.edges,start=selected?sim.routeIndex:0,first=edges[start];
    const following=first===sim.ego.edge&&sim.ego.motion==='road';
    const t=following?sim.ego.t:(start?0:choice.startT);
    c.beginPath();
    let drawing=false;
    for(let j=start;j<edges.length;j++){
      const edge=edges[j];
      if(mode==='follow'&&(Math.max(X(edge.a.x),X(edge.b.x))< -30*v.scale||Math.min(X(edge.a.x),X(edge.b.x))>w+30*v.scale||
        Math.max(Z(edge.a.z),Z(edge.b.z))< -30*v.scale||Math.min(Z(edge.a.z),Z(edge.b.z))>h+30*v.scale)){drawing=false;continue;}
      const from=j===start?t:0;
      for(const at of [from,...routeStations(choice,j).filter(s=>s>from)]){
        const [x,z]=routePoint(choice,j,at);
        if(drawing)c.lineTo(X(x),Z(z));else c.moveTo(X(x),Z(z));
        drawing=true;
      }
    }
    c.lineWidth=selected?6:4;c.strokeStyle='#202823';c.stroke();
    c.lineWidth=selected?3.5:2.3;c.strokeStyle=selected?'#ff9d62':'#8daba9';c.stroke();
  }
  if(mode==='overview')sim.choices.forEach((r,i)=>{if(i!==sim.selectedRoute)drawRoute(r,false);});
  drawRoute(sim.choices[sim.selectedRoute],true);
  function tag(label,x,y){
    c.font='600 11px system-ui';
    const width=Math.min(w-8,c.measureText(label).width+12),left=clamp(x-width/2,4,w-width-4),top=clamp(y,4,h-21);
    used.push({x:left+width/2,y:top+9,width});
    c.fillStyle='#1a211ef2';c.fillRect(left,top,width,17);c.fillStyle='#eff3e9';c.textAlign='center';c.fillText(label,left+width/2,top+12,width-8);
  }
  const ex=X(sim.ego.x),ez=Z(sim.ego.z),gx=X(sim.goal.x),gz=Z(sim.goal.z);
  if(mode==='follow'){
    c.fillStyle='#b7c7bd';
    for(const a of sim.actors){
      if(!['car','van','bus'].includes(a.kind)||Math.abs(a.y-sim.ego.y)>5)continue;
      const x=X(a.x),y=Z(a.z);if(x<0||x>w||y<0||y>h)continue;
      c.save();c.translate(x,y);c.rotate(-a.yaw);
      const length=Math.max(4,(a.kind==='bus'?11.6:4.5)*v.scale);
      c.fillRect(-1.2,-length/2,2.4,length);c.restore();
    }
  }
  if(gx>-8&&gx<w+8&&gz>-12&&gz<h+12){
    c.save();c.translate(gx,gz);c.strokeStyle='#12201a';c.lineWidth=4;c.beginPath();c.moveTo(0,0);c.lineTo(0,-15);c.stroke();
    c.strokeStyle='#fff2c8';c.lineWidth=2;c.stroke();c.fillStyle='#ffcd74';c.fillRect(1,-15,11,7);c.fillStyle='#46392d';c.fillRect(1,-15,4,3.5);c.fillRect(5,-11.5,4,3.5);c.restore();
    if(mode!=='follow')tag(shortStreet(sim.destination.label),gx,gz-35);
  }else if(mode==='follow'&&ex>=0&&ex<=w&&ez>=0&&ez<=h){
    const dx=gx-ex,dy=gz-ez,bx=dx>0?w-14:14,by=dy>0?h-15:15;
    const t=Math.min(dx?(bx-ex)/dx:Infinity,dy?(by-ez)/dy:Infinity);
    const x=ex+dx*t,y=ez+dy*t;
    c.save();c.translate(x,y);c.rotate(Math.atan2(dy,dx));c.fillStyle='#ffcd74';c.strokeStyle='#19211c';c.lineWidth=2;
    c.beginPath();c.moveTo(7,0);c.lineTo(-4,-4);c.lineTo(-4,4);c.closePath();c.stroke();c.fill();c.restore();
    const label=sim.destination.id==='nike'?'Nike WHQ':shortStreet(sim.destination.label);
    c.font='600 11px system-ui';
    tag(label,x+(dx<0?1:-1)*(c.measureText(label).width/2+13),y-9);
  }
  c.save();c.translate(ex,ez);c.rotate(Math.PI-sim.ego.yaw);
  c.beginPath();c.moveTo(0,-8.5);c.lineTo(6.8,6.8);c.lineTo(0,4.4);c.lineTo(-6.8,6.8);c.closePath();
  c.lineWidth=2;c.strokeStyle='#f4faf5';c.fillStyle='#2699ca';c.stroke();c.fill();c.restore();
  if(mode!=='follow')tag('You',ex,ez+9);
  used.push({x:ex,y:ez,width:19},{x:gx+4,y:gz-8,width:16});
  c.textAlign='center';c.lineWidth=3;c.strokeStyle='#202824';
  for(const entry of base.names){
    const x=entry.x+bx,y=entry.y+by;
    c.font=entry.place?'bold 12px system-ui':entry.water?'italic 11px system-ui':'500 10px system-ui';
    const width=c.measureText(entry.label).width;
    if(x-width/2<4||x+width/2>w-4||y<19||y>h-20||used.some(q=>Math.abs(q.x-x)<(q.width+width)/2+8&&Math.abs(q.y-y)<17))continue;
    c.fillStyle=entry.water?'#b9e7ef':'#e0eae3';c.strokeText(entry.label,x,y);c.fillText(entry.label,x,y);
    used.push({x,y,width});
  }
  c.font='bold 10px system-ui';c.textAlign='left';c.fillStyle='#e5eee7';c.lineWidth=3;c.strokeStyle='#202824';
  c.strokeText('↑ N',8,13);c.fillText('↑ N',8,13);
  const feet=[20,50,100,200,500,1000,2640,5280,10560].filter(ft=>ft*.3048*v.scale<Math.min(82,w*.27)).at(-1);
  if(feet){
    const length=feet*.3048*v.scale,label=feet>=2640?feet/5280+' mi':feet+' ft';
    c.strokeText(label,8,h-9);c.fillText(label,8,h-9);
    c.beginPath();c.moveTo(8,h-5);c.lineTo(8+length,h-5);c.stroke();c.lineWidth=1;c.strokeStyle='#dce5de';c.stroke();
  }
  return v;
}
