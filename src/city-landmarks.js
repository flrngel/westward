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
  }else{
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
