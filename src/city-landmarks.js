import * as THREE from 'three';
import { GeometryBatch } from './city-surfaces.js';
import { inRing } from './city-buildings.js';
import { roadWidth } from './road-utils.js';

function signTexture(kind) {
  const canvas=document.createElement('canvas');
  canvas.width=512;canvas.height=kind==='stag'?384:192;
  const c=canvas.getContext('2d');
  if(kind==='stag') {
    c.lineCap='round';c.lineJoin='round';
    const outline=[[55,115],[85,103],[105,107],[121,103],[141,116],[172,115],[194,124],[217,122],[247,128],[275,126],[300,131],[331,127],[361,130],[397,124],[424,134],[416,154],[423,165],[406,177],[403,191],[391,209],[392,224],[378,251],[378,271],[89,265],[49,251],[50,232],[42,219],[51,196],[44,180],[56,152]];
    c.beginPath();outline.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.closePath();c.fillStyle='#24413e';c.fill();
    c.strokeStyle='#f2b993';c.lineWidth=5;c.stroke();
    c.textAlign='center';c.fillStyle='#ffe6be';
    c.font='bold italic 70px Georgia';c.fillText('Portland',235,197);
    c.font='bold 38px sans-serif';c.fillText('O R E G O N',232,247);
    c.fillStyle='#314741';c.fillRect(92,281,285,38);
    c.fillStyle='#e4b779';c.font='bold 21px monospace';c.fillText('O L D   T O W N',233,307);
    // The leaping stag and antlers sit above the outline of Oregon.
    c.beginPath();const stag=[[205,101],[213,89],[229,84],[245,73],[268,70],[291,75],[308,57],[313,40],[322,36],[333,43],[345,43],[351,48],[341,56],[326,57],[322,75],[307,94],[326,100],[345,116],[340,120],[319,109],[297,106],[282,96],[257,98],[245,109],[237,108],[235,103],[214,113],[205,120],[199,117],[211,104]];
    stag.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.closePath();c.fillStyle='#f6e7c9';c.fill();
    c.strokeStyle='#f6e7c9';c.lineWidth=4;
    for(const pts of [[[318,39],[311,27],[299,20],[295,10]],[[307,25],[301,10]],[[314,29],[316,14],[312,4]],[[321,38],[326,26],[325,12]],[[326,27],[337,19],[338,11]]]){
      c.beginPath();pts.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.stroke();
    }
  } else if(kind==='gateway') {
    c.fillStyle='#efe4c0';c.fillRect(0,0,512,192);
    c.strokeStyle='#b78736';c.lineWidth=12;c.strokeRect(6,6,500,180);
    c.fillStyle='#8b3629';c.textAlign='center';c.textBaseline='middle';
    c.font='bold 77px "Songti TC", serif';c.fillText('波特蘭華埠',256,103);
  } else {
    c.fillStyle=kind==='powells'?'#295e59':'#2f4846';c.fillRect(0,0,512,192);
    c.strokeStyle='#ddbb8e';c.lineWidth=5;c.strokeRect(8,8,496,176);
    c.fillStyle='#fff0cc';c.textAlign='center';c.font='bold 66px Georgia';
    c.fillText(kind==='powells'?'POWELL’S':'UNION',256,89);
    c.font='bold 36px sans-serif';c.fillText(kind==='powells'?'CITY OF BOOKS':'STATION',256,145);
  }
  const t=new THREE.CanvasTexture(canvas);t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=4;return t;
}

function strut(batch,a,b,r,color) {
  const av=new THREE.Vector3(...a),bv=new THREE.Vector3(...b);
  const dir=bv.clone().sub(av).normalize();
  const basis=Math.abs(dir.y)>.9?new THREE.Vector3(1,0,0):new THREE.Vector3(0,1,0);
  const u=dir.clone().cross(basis).normalize().multiplyScalar(r);
  const v=dir.clone().cross(u).normalize().multiplyScalar(r);
  const off=[u.clone().add(v),u.clone().sub(v),u.clone().negate().sub(v),v.clone().sub(u)];
  const one=off.map(d=>av.clone().add(d).toArray()),two=off.map(d=>bv.clone().add(d).toArray());
  for(let i=0;i<4;i++)batch.face([one[i],one[(i+1)%4],two[(i+1)%4],two[i]],color);
}

// Build the landmark shapes into the shared static geometry and shadow pass.
function loft(batch,point,rings,color,sides=12) {
  const vertices=rings.map(([u,h,v,rx,rz])=>Array.from({length:sides},(_,i)=>{
    const a=i*Math.PI*2/sides;
    return point(u+rx*Math.cos(a),h,v+rz*Math.sin(a));
  }));
  for(let j=1;j<vertices.length;j++)for(let i=0;i<sides;i++){
    const n=(i+1)%sides;
    batch.face([vertices[j-1][i],vertices[j][i],vertices[j][n],vertices[j-1][n]],color);
  }
  const last=rings.at(-1),top=point(last[0],last[1],last[2]);
  for(let i=0;i<sides;i++)batch.face([top,vertices.at(-1)[i],vertices.at(-1)[(i+1)%sides]],color);
}

function chinatownGate(batch,x,z,y,sign) {
  // Fourth Avenue heads two degrees west of north at the OSM gate node.
  const yaw=-.027,cs=Math.cos(yaw),sn=Math.sin(yaw);
  const pt=(u,h,v)=>[x+cs*u-sn*v,y+h,z+sn*u+cs*v];
  function beam(u,h,v,w,height,depth,color){
    const p=pt(u,h,v);batch.box(p[0],p[1],p[2],w,height,depth,color,yaw);
  }
  for(const side of [-1,1]) for(const [offset,height] of [[5.05,9.4],[8.4,6.35]]){
    const u=side*offset;
    loft(batch,pt,[[u,.1,0,.63,.63],[u,.65,0,.68,.68],[u,1.0,0,.46,.46]],0xc9c3ae);
    loft(batch,pt,[[u,.95,0,.39,.39],[u,height,0,.32,.32]],0xa3342f);
    for(const h of [1.05,height-.55])loft(batch,pt,[[u,h,0,.42,.42],[u,h+.12,0,.42,.42]],0xd7a646);
  }
  function roof(center,halfWidth,height,depth,rise) {
    const tile=0xc77e32,trim=0xdbac59;
    for(const side of [-1,1]) {
      const profile=(u,t)=>{
        const end=Math.min(1,Math.abs(u/halfWidth));
        const extension=halfWidth*(.79+.21*t);
        return pt(center+u/halfWidth*extension,height+rise*(1-t)**1.7+.62*end**4*t,side*depth*t);
      };
      for(let i=0;i<16;i++){
        const a=-halfWidth+2*halfWidth*i/16,b=a+halfWidth/8;
        for(let j=0;j<3;j++){
          const t=j/3,n=(j+1)/3;
          batch.face([profile(a,t),profile(b,t),profile(b,n),profile(a,n)],tile);
        }
        strut(batch,profile(a,1),profile(b,1),.085,trim);
        strut(batch,profile(a,0),profile(b,0),.075,trim);
        strut(batch,profile(a,.36),profile(a,1),.028,trim);
      }
    }
  }
  for(const side of [-1,1]) {
    const u=side*6.8;
    beam(u,5.5,0,4.1,.68,.67,0x24645c);beam(u,5.89,0,4.1,.12,.77,0xc99b46);
    roof(u,2.8,6.47,1.4,1.18);
    // Small bronze guardian lions sit beside the road-facing outer posts.
    const lion=side*7.1;
    beam(lion,.1,1.17,1.05,.77,.98,0x96968b);
    loft(batch,pt,[[lion,.88,1.2,.4,.45],[lion,1.49,1.23,.32,.4],[lion,1.84,1.4,.4,.37],[lion,2.07,1.43,.22,.22]],0x657465);
  }
  beam(0,6.92,0,10.8,.87,.9,0x276763);beam(0,7.09,0,10.7,.12,1.06,0xd3a543);
  roof(0,6.3,7.97,1.65,1.24);
  beam(0,8.82,0,9.65,1.27,.94,0x426960);
  for(const v of [-.55,.55]) {
    const p=pt(0,9.42,v);
    sign('gateway',...p,4.25,1.06,v>0?-yaw:Math.PI-yaw);
  }
  roof(0,5.86,10.13,1.83,1.25);
}

function portlandia(batch,item,x,z,elevation) {
  // Project the statue marker onto its closest facade. The OSM point itself
  // sits inside the building footprint; the balcony projects toward Fifth.
  let nearest=Infinity,origin,direction;
  for(let i=0;i<item.p.length;i++) {
    const a=item.p[i],b=item.p[(i+1)%item.p.length],dx=b[0]-a[0],dz=b[1]-a[1],l=Math.hypot(dx,dz);
    if(!l)continue;
    const t=Math.min(1,Math.max(0,((x-a[0])*dx+(z-a[1])*dz)/(l*l)));
    const fx=a[0]+t*dx,fz=a[1]+t*dz,d=Math.hypot(x-fx,z-fz);
    if(d<nearest){nearest=d;origin=[fx,fz];direction=[dx/l,dz/l];}
  }
  if(!origin)return;
  const [fx,fz]=origin,[ux,uz]=direction, nx=uz,nz=-ux, base=elevation(fx,fz)+10;
  const pt=(u,h,v)=>[fx+ux*u+nx*v,base+h,fz+uz*u+nz*v];
  const yaw=Math.atan2(uz,ux),plinth=pt(0,0,1.55);
  function portico(u,h,v,w,height,depth,color) {
    const p=pt(u,h,v);batch.box(p[0],p[1],p[2],w,height,depth,color,yaw);
  }
  // Below the figure the Portland Building has a recessed entrance within
  // its blue-green lower facade. Add the landing and entrance frame together.
  portico(0,-9.7,.12,15.8,21,.28,0x44716b);
  portico(0,-9.7,.35,8.1,7.7,.28,0x344e52);
  for(const side of [-1,1]){
    portico(side*6.35,-9.7,.48,1.55,15.2,1.2,0x537d73);
    portico(side*4.65,-9.7,1.32,.96,9.4,1.1,0x678880);
    strut(batch,pt(side*4.55,-2.5,.8),pt(side*4.55,-.84,3.3),.26,0x728780);
  }
  batch.box(plinth[0],base-.85,plinth[2],11.6,.85,4.6,0xb8aaa0,yaw);
  const bronze=0x8f684f,shade=0x745744,light=0xa07b5f;
  // Draped kneeling figure, with one bent knee and the other leg folded back.
  loft(batch,pt,[[-.2,0,1.55,2.4,1.25],[-.1,.8,1.72,2.1,1.35],[-.5,2.6,1.77,1.56,1.08],[-.54,3.3,1.55,1.4,.95]],bronze);
  loft(batch,pt,[[1.15,.2,2.0,.75,.8],[1.38,1.8,2.62,.86,.86],[1.25,3.47,2.92,.98,.9],[1.04,4.1,2.6,.75,.8]],light);
  loft(batch,pt,[[-.45,2.72,1.54,1.42,1.0],[-.45,4.25,1.82,1.1,.91],[-.32,5.84,2.44,1.48,1.14],[-.21,6.6,2.62,1.37,.87],[-.12,6.85,2.72,.58,.47]],bronze);
  loft(batch,pt,[[-.22,6.57,2.69,.54,.46],[-.2,7.04,2.96,.71,.58],[-.27,7.89,2.78,.89,.75],[-.34,8.32,2.53,.83,.62],[-.35,8.61,2.49,.42,.39]],light);
  loft(batch,pt,[[-.51,5.94,1.83,.63,.52],[-.49,7.42,2.03,.79,.71],[-.34,8.27,2.36,.85,.61],[-.36,8.59,2.43,.5,.4]],shade);
  loft(batch,pt,[[-.15,7.18,3.29,.37,.21],[-.15,7.54,3.4,.35,.25],[-.16,7.88,3.12,.46,.23]],light);
  loft(batch,pt,[[-.15,7.54,3.48,.12,.13],[-.15,7.64,3.64,.16,.16],[-.15,7.87,3.36,.14,.1]],light);
  const limb=(a,b,r,color=bronze)=>strut(batch,pt(...a),pt(...b),r,color);
  for(let i=0;i<5;i++){
    const u=-1.5+i*.47;
    limb([u*.49-.45,3.18,2.41],[u,1.1,2.76],.09,shade);
    limb([u,1.1,2.76],[u*1.21,.22,2.68],.09,light);
  }
  for(const u of [-.61,-.17,.27,.67])
    limb([u-.24,6.4,1.99],[u+.57,4.41,2.83],.11,shade);
  limb([.89,6.18,2.69],[1.68,4.88,3.94],.47);
  limb([1.68,4.88,3.94],[1.83,3.22,5.28],.32);
  limb([1.83,3.22,5.28],[1.63,2.82,5.96],.23,light);
  for(let i=0;i<4;i++)limb([1.44+i*.12,2.84,5.82],[1.41+i*.14,2.55,6.27-i*.06],.061,light);
  limb([-1.52,6.29,2.49],[-2.19,5.1,2.74],.41);
  limb([-2.19,5.1,2.74],[-2.63,5.91,3.02],.3,light);
  limb([-2.6,.08,3.04],[-2.6,9.58,3.04],.12,shade);
  for(const s of [-1,0,1]){
    limb([-2.6,8.65,3.04],[-2.6+s*.56,9.12,3.04],.105,shade);
    limb([-2.6+s*.56,9.12,3.04],[-2.6+s*.60,10.18+(s===0?.32:0),3.04],.083,light);
  }
}

export function createLandmarks(data,items,terrain,roadHeight,material) {
  const group=new THREE.Group(), batch=new GeometryBatch(), disposables=[];
  const yAt=(x,z)=>terrain.elevation(x,z);
  function roofAt(x,z,fallback) {
    let h=0;
    for(const item of items) if(Math.abs(item.x-x)<100 && Math.abs(item.z-z)<100 && inRing(x,z,item.p)) h=Math.max(h,item.b.h);
    return yAt(x,z)+(h||fallback);
  }
  function sign(kind,x,y,z,width,height,yaw){
    const tex=signTexture(kind);
    const mat=new THREE.MeshBasicMaterial({map:tex,transparent:true,alphaTest:.2,side:THREE.DoubleSide});
    const g=new THREE.PlaneGeometry(width,height);
    const mesh=new THREE.Mesh(g,mat);mesh.position.set(x,y,z);mesh.rotation.y=yaw;group.add(mesh);
    disposables.push(g,mat,tex);
  }
  for(const landmark of data.landmarks||[]){
    const [x,z]=landmark.p;
    if(landmark.name==='Chinatown Gateway')chinatownGate(batch,x,z,yAt(x,z),sign);
    if(landmark.name==='Portlandia' && landmark.kind==='statue'){
      const building=items.find(it=>it.b.name==='The Portland Building');
      if(building)portlandia(batch,building,x,z,yAt);
    }
    if(landmark.name==='Portland Oregon Sign'){
      const base=roofAt(x-4,z,16.2);
      for(const dz of [-5.6,5.6]){
        batch.box(x,base-.3,z+dz,.19,9,.2,0x655e50);
        strut(batch,[x-3,base,z+dz],[x,base+7.7,z+dz],.095,0x766f60);
      }
      strut(batch,[x,base+2,z-5.6],[x,base+6,z+5.6],.08,0x766f60);
      sign('stag',x+.16,base+6.5,z,20,15,Math.PI/2);
    }
    if(landmark.name==="Powell's City of Books"){
      const nearby=items.filter(it=>Math.abs(it.x-x)<42 && Math.abs(it.z-z)<42);
      const item=nearby.find(i=>inRing(x,z,i.p))||nearby.sort((a,b)=>Math.hypot(a.x-x,a.z-z)-Math.hypot(b.x-x,b.z-z))[0];
      if(item) {
        let edge=0,best=-Infinity;
        for(let i=0;i<item.p.length;i++){
          const a=item.p[i],b=item.p[(i+1)%item.p.length];
          const score=(a[1]+b[1])/2+Math.min(10,Math.hypot(b[0]-a[0],b[1]-a[1]))*.1;
          if(score>best && Math.hypot(b[0]-a[0],b[1]-a[1])>4){best=score;edge=i;}
        }
        const a=item.p[edge],b=item.p[(edge+1)%item.p.length],sx=(a[0]+b[0])/2,sz=(a[1]+b[1])/2;
        const yaw=Math.atan2(b[1]-a[1],b[0]-a[0]);
        sign('powells',sx+Math.sin(yaw)*.2,yAt(sx,sz)+4.45,sz-Math.cos(yaw)*.2,9,3.35,Math.PI-yaw);
      }
    }
    if(landmark.name==='Allow Me'){
      const y=yAt(x,z)+.14;
      batch.box(x,y,z,.9,.12,.72,0xa69c83);
      for(const off of [-.13,.13])strut(batch,[x+off,y+.12,z],[x+off*.5,y+1.02,z],.07,0x566052);
      batch.box(x,y+.96,z,.47,.7,.29,0x66705e);
      batch.box(x,y+1.65,z,.25,.29,.24,0x697261);
      strut(batch,[x+.16,y+1.53,z],[x+.55,y+1.44,z],.055,0x606b5a);
      strut(batch,[x+.47,y+1.19,z],[x+.47,y+2.38,z],.028,0x5b6252);
      for(let i=0;i<9;i++){
        const a=i*2*Math.PI/9,b=(i+1)*2*Math.PI/9;
        batch.face([[x+.47,y+2.44,z],[x+.47+.69*Math.cos(a),y+2.21,z+.69*Math.sin(a)],[x+.47+.69*Math.cos(b),y+2.21,z+.69*Math.sin(b)]],0x656e5c);
      }
    }
    if(landmark.name==='Pioneer Courthouse Square'){
      const y=yAt(x,z)+.05, yaw=-.5;
      batch.box(x,y,z,46,.13,42,0xb2775e,yaw);
      for(let row=0;row<4;row++){
        const d=-16+row*1.4;
        batch.box(x-Math.sin(yaw)*d,y+.14,z+Math.cos(yaw)*d,36-row*2,.4*(4-row),1.7,0xb48066,yaw);
      }
    }
  }
  const burn=data.roads.filter(r=>r.bridge && r.name==='Burnside Bridge');
  function deck(x){
    for(const r of burn)for(let i=0;i<r.p.length-1;i++){
      const a=r.p[i],b=r.p[i+1];
      if(x<Math.min(a[0],b[0])||x>Math.max(a[0],b[0]))continue;
      const z=a[1]+(b[1]-a[1])*(x-a[0])/(b[0]-a[0]||1);
      return {z,y:roadHeight(r,x,z,i),hw:roadWidth(r)/2+1.5};
    }
    return null;
  }
  // Burnside's side trusses sit underneath its road deck; its two small
  // octagonal control houses flank the movable span.
  for(const [x1,x2] of [[839,930],[1006,1100]]){
    for(const side of [-1,1])for(let i=0;i<9;i++){
      const a=x1+(x2-x1)*i/9,b=x1+(x2-x1)*(i+1)/9;
      const p=deck(a),q=deck(b);if(!p||!q)continue;
      const z1=p.z+side*(p.hw-.45),z2=q.z+side*(q.hw-.45);
      strut(batch,[a,p.y-.4,z1],[b,q.y-.4,z2],.23,0x5a655c);
      strut(batch,[a,p.y-3.7,z1],[b,q.y-3.7,z2],.16,0x5a655c);
      strut(batch,[a,p.y-(i%2?.55:3.6),z1],[b,q.y-(i%2?3.6:.55),z2],.15,0x5a655c);
    }
  }
  for(const [x,side] of [[933,-1],[1007,1]]){
    const p=deck(x);if(!p)continue;
    const z=p.z+side*(p.hw+1.3),bottom=yAt(x,z)-.5;
    batch.box(x,bottom,z,5,Math.max(1,p.y-bottom),5,0xa7a89a);
    for(let i=0;i<8;i++){
      const a=(i+.5)*Math.PI/4,b=a+Math.PI/4;
      const A=[x+2.7*Math.cos(a),p.y,z+2.7*Math.sin(a)],B=[x+2.7*Math.cos(b),p.y,z+2.7*Math.sin(b)];
      batch.face([A,[A[0],p.y+3.65,A[2]],[B[0],p.y+3.65,B[2]],B],0xd6b991);
      const A2=[A[0]*.81+B[0]*.19,p.y+1.1,A[2]*.81+B[2]*.19],B2=[A[0]*.19+B[0]*.81,p.y+1.1,A[2]*.19+B[2]*.81];
      const shift=[Math.cos((a+b)/2)*.026,Math.sin((a+b)/2)*.026];
      batch.face([A2,B2,[B2[0],p.y+2.95,B2[2]],[A2[0],p.y+2.95,A2[2]]].map(v=>[v[0]+shift[0],v[1],v[2]+shift[1]]),0x64828a);
      batch.face([[x,p.y+5.6,z],[x+3.18*Math.cos(a),p.y+3.6,z+3.18*Math.sin(a)],[x+3.18*Math.cos(b),p.y+3.6,z+3.18*Math.sin(b)]],0x975f46);
    }
  }
  // The Steel Bridge's two lift towers and through-truss girders share the
  // roadway alignment of the mapped crossing, near Union Station.
  const steel=data.roads.filter(r=>r.name==='Steel Bridge');
  if(steel.length){
    const x1=825,z1=-824,x2=961,z2=-913;
    const dx=x2-x1,dz=z2-z1,len=Math.hypot(dx,dz),nx=-dz/len,nz=dx/len;
    const nearest=steel.reduce((acc,r)=>Math.hypot(r.p[0][0]-x1,r.p[0][1]-z1)<Math.hypot(acc.p[0][0]-x1,acc.p[0][1]-z1)?r:acc);
    const y=roadHeight(nearest,x1,z1),color=0x52615c;
    function pt(s,off,h){return [x1+dx*s+nx*off,y+h,z1+dz*s+nz*off];}
    for(const off of [-10,10]){
      for(let i=0;i<16;i++){
        const a=i/16,b=(i+1)/16;
        strut(batch,pt(a,off,9),pt(b,off,9),.30,color);
        strut(batch,pt(a,off,0),pt(b,off,0),.27,color);
        strut(batch,pt(a,off,i%2?.5:9),pt(b,off,i%2?9:.5),.22,color);
      }
      for(const t of [.25,.69]) {
        for(const s of [t,t+.075])strut(batch,pt(s,off,-2),pt(s,off,29),.50,color);
        strut(batch,pt(t,off,28),pt(t+.075,off,28),.53,color);
        strut(batch,pt(t,off,12),pt(t+.075,off,23),.32,color);
        strut(batch,pt(t+.075,off,12),pt(t,off,23),.32,color);
      }
    }
    for(const t of [.25,.325,.69,.765])strut(batch,pt(t,-10,28),pt(t,10,28),.5,color);
  }
  const mesh=batch.mesh(material);
  if(mesh){group.add(mesh);disposables.push(mesh.geometry);}
  return {group,dispose(){for(const d of disposables)d.dispose();}};
}
