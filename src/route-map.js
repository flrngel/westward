import {locations,clamp} from './road-utils.js';
export function renderMap(canvas,sim){
  const ratio=Math.min(devicePixelRatio,2),w=Math.max(160,canvas.clientWidth),h=Math.max(95,canvas.clientHeight);
  canvas.width=w*ratio;canvas.height=h*ratio;
  const c=canvas.getContext('2d');c.scale(ratio,ratio);
  const route=sim.route;
  const points=route.length?[route[0].a,...route.map(e=>e.b)]:[sim.ego,sim.goal];
  let x0=Infinity,x1=-Infinity,z0=Infinity,z1=-Infinity;
  for(const p of points){x0=Math.min(x0,p.x);x1=Math.max(x1,p.x);z0=Math.min(z0,p.z);z1=Math.max(z1,p.z);}
  const scale=Math.min((w-60)/Math.max(300,x1-x0),(h-35)/Math.max(220,z1-z0));
  const X=x=>(x-(x0+x1)/2)*scale+w/2,Z=z=>(z-(z0+z1)/2)*scale+h/2;
  const onScreen=(x,z)=>X(x)>-36&&X(x)<w+36&&Z(z)>-30&&Z(z)<h+30;
  c.fillStyle='#202727';c.fillRect(0,0,w,h);
  for(const a of sim.data.areas){
    if(a.kind==='parking'||!a.p.some(p=>onScreen(...p)))continue;
    c.fillStyle=a.kind==='water'?'#42606a':'#2d3c33';c.beginPath();
    a.p.forEach(([x,z],i)=>i?c.lineTo(X(x),Z(z)):c.moveTo(X(x),Z(z)));c.closePath();c.fill();
  }
  c.lineCap='round';c.lineJoin='round';
  for(const r of sim.data.roads){
    if(r.kind==='service'||!r.p.some(p=>onScreen(...p)))continue;
    const major=/motorway|trunk|primary/.test(r.kind);
    c.strokeStyle=major?'#58665f':'#3e4945';c.lineWidth=major?1.1:.45;
    c.beginPath();r.p.forEach(([x,z],i)=>i?c.lineTo(X(x),Z(z)):c.moveTo(X(x),Z(z)));c.stroke();
  }
  if(route.length){
    c.beginPath();points.forEach((p,i)=>i?c.lineTo(X(p.x),Z(p.z)):c.moveTo(X(p.x),Z(p.z)));
    c.strokeStyle='#29231b';c.lineWidth=4.5;c.stroke();c.strokeStyle='#ff9958';c.lineWidth=2.5;c.stroke();
  }
  for(const [p,fill] of [[sim.goal,'#ecebe2'],[sim.ego,'#ff9250']]){
    c.beginPath();c.arc(X(p.x),Z(p.z),3.7,0,Math.PI*2);c.fillStyle=fill;c.fill();c.lineWidth=1.4;c.strokeStyle='#202626';c.stroke();
  }
  c.font='600 9px system-ui';c.fillStyle='#e0e2dc';
  const labels=[[sim.origin,sim.origin.id==='burnside'?'PORTLAND':sim.origin.label.toUpperCase()],[sim.destination,sim.destination.id==='beaverton'?'BEAVERTON':sim.destination.label.toUpperCase()]];
  for(const [place,label] of labels){
    const [x,z]=locations.find(l=>l.id===place.id).point;const width=c.measureText(label).width;
    c.shadowColor='#182020';c.shadowBlur=3;c.fillText(label,clamp(X(x)-width/2,5,w-5-width),clamp(Z(z)-8,12,h-3));
  }
}
