// Detached teacher: search rack commands while tracking distance through a sharp bend.
export function track(e,road,st,idx,sh,pursuit){
 const yaw=(s)=>{const a=road.at(s-1.5),b=road.at(s+1.5);return Math.atan2(b[0]-a[0],b[1]-a[1])};
 const angle=(v)=>Math.atan2(Math.sin(v),Math.cos(v));
 let sharp=0;for(const d of [0,3,6,10,15])sharp=Math.max(sharp,Math.abs(angle(yaw(st+d)-e.yaw)),Math.abs(angle(yaw(st+d+4)-yaw(st+d))));
 if(sharp<.36)return {steer:pursuit,cap:Infinity};
 const v=Math.max(2.4,Math.min(6,Math.abs(e.speed))),ds=.36,controls=[-1,-.6,0,.6,1];
 let beam=[{x:e.x,z:e.z,h:e.yaw,w:e.wheelDeg/450,s:st,ix:idx,u:pursuit,cost:0,first:pursuit}];
 for(let stage=0;stage<8;stage++){
  const list=[];
  for(const row of beam){
   for(const u of [...controls,pursuit]){
    let {x,z,h,w,ix,s,cost}=row;cost+=.015*Math.abs(row.u-u);
    for(let j=0;j<5;j++){
      w+=Math.max(-520/450*ds/v,Math.min(520/450*ds/v,u-w));const k=Math.tan(w*450/14.5*Math.PI/180)/2.8;
      const mid=h-.5*ds*k; x+=ds*(Math.sin(mid)-1.38*k*Math.cos(mid)); z+=ds*(Math.cos(mid)+1.38*k*Math.sin(mid));h-=ds*k;
      const p=road.project(x,z,ix,-4,7),err=p.side-sh(p.s),a=angle(h-yaw(p.s)),d=p.s-s;
      cost+=ds*(.50*err*err+17*Math.max(0,Math.abs(err)-1.10)**2 +.55*a*a+.45*Math.max(0,.2*ds-d)/ds);
      ix=p.ix;s=p.s;
    }
    list.push({x,z,h,w,ix,s,cost,u,first:stage?row.first:u})
   }
  }
  list.sort((a,b)=>a.cost-b.cost);const cells=new Set();beam=[];for(const q of list){const c=[Math.round(q.x*4),Math.round(q.z*4),Math.round(q.h*15),Math.round(q.w*5)].join(',');if(cells.has(c))continue;cells.add(c);beam.push(q);if(beam.length>=8)break;}
 }
 return {steer:beam[0].first,cap:Math.max(2.1,Math.min(8,3.6/Math.sqrt(sharp)))};
}
