import * as T from 'three';
import {roadWidth} from './road-utils.js';
import {pedestrianSignal,signalState} from './traffic-signals.js';

const colors=['red','amber','green'];
const lit=[0xff302c,0xffbd24,0x23f39a],dark=[0x461b1a,0x49351c,0x143d2d];
function paintedSign(paint){
  const canvas=document.createElement('canvas');canvas.width=canvas.height=128;
  paint(canvas.getContext('2d'));
  const texture=new T.CanvasTexture(canvas);texture.colorSpace=T.SRGBColorSpace;
  return new T.MeshBasicMaterial({map:texture,alphaTest:.45,toneMapped:false});
}
function stopSign(c){
  c.beginPath();
  for(let i=0;i<8;i++){
    const a=(i+.5)*Math.PI/4,x=64+Math.cos(a)*61,y=64+Math.sin(a)*61;
    if(i)c.lineTo(x,y);else c.moveTo(x,y);
  }
  c.closePath();c.fillStyle='#bf2724';c.fill();c.lineWidth=4;c.strokeStyle='#fff9e8';c.stroke();
  c.fillStyle='#fff';c.textAlign='center';c.font='bold 38px sans-serif';c.fillText('STOP',64,78);
}
function walkIcon(c){
  c.fillStyle=c.strokeStyle='white';c.beginPath();c.arc(74,19,12,0,2*Math.PI);c.fill();
  c.lineWidth=13;c.lineCap=c.lineJoin='round';
  for(const points of [[[33,62],[47,41],[66,38],[78,56],[99,64]],[[63,41],[54,76],[77,88],[87,113]],[[54,76],[42,97],[25,113]]]){
    c.beginPath();points.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.stroke();
  }
}
function handIcon(c){
  c.fillStyle='white';c.strokeStyle='white';c.lineCap='round';c.lineWidth=13;
  for(const [x,y] of [[43,34],[58,22],[73,16],[88,29]]){
    c.beginPath();c.moveTo(x,y);c.lineTo(x,79);c.stroke();
  }
  c.beginPath();c.moveTo(29,61);c.lineTo(48,88);c.stroke();
  c.beginPath();c.ellipse(66,81,29,33,0,0,2*Math.PI);c.fill();
}
export class StreetSignals{
  constructor(scene,city){
    this.scene=scene;this.city=city;
    const steel=new T.MeshStandardMaterial({color:0x687275,metalness:.42,roughness:.65});
    const black=new T.MeshStandardMaterial({color:0x171d20,roughness:.9});
    const basic=new T.MeshBasicMaterial({color:0xffffff,toneMapped:false});
    const plane=new T.PlaneGeometry(),box=new T.BoxGeometry();
    this.assets={
      post:[new T.CylinderGeometry(1,1,1,8),steel],arm:[box,steel],housing:[box,black],
      lens:[new T.CircleGeometry(1,20),basic],stop:[plane,paintedSign(stopSign)],
      walk:[plane,paintedSign(walkIcon)],hand:[plane,paintedSign(handIcon)]
    };
    this.color=new T.Color();
  }
  rebuild(sim){
    if(this.group){
      this.scene.remove(this.group);
      for(const mesh of this.group.children)mesh.dispose();
    }
    const ego=sim.ego;this.center=[ego.x,ego.z];this.group=new T.Group();
    this.heads=[];this.crossings=[];
    const nearby=sim.net.nearby(ego.x,ego.z,2),local=(x,z)=>Math.hypot(x-ego.x,z-ego.z)<215;
    const instances=Object.fromEntries(Object.keys(this.assets).map(k=>[k,[]]));
    const part=new T.Object3D();
    function add(kind,x,y,z,yaw,sx,sy,sz=1){
      part.position.set(x,y,z);part.rotation.set(0,yaw,0);part.scale.set(sx,sy,sz);part.updateMatrix();
      return instances[kind].push(part.matrix.clone())-1;
    }
    for(const e of nearby){
      const line=e.light;
      if(!line||!local(...line.head))continue;
      const {entry,pole:[px,pz],head:[hx,hz]}=line;
      const y=this.city.roadElevation(entry.road,px,pz),yaw=entry.yaw+Math.PI;
      const dx=hx-px,dz=hz-pz;
      add('post',px,y+3.2,pz,0,.118,6.4,.118);
      add('arm',(px+hx)/2,y+6.3,(pz+hz)/2,Math.atan2(dx,dz),.14,.18,Math.hypot(dx,dz)+.25);
      add('housing',hx,y+5.62,hz,yaw,.59,1.41,.34);
      const index=instances.lens.length;
      for(let i=0;i<3;i++){
        const ly=y+6.04-i*.42;
        add('lens',hx-entry.ux*.176,ly,hz-entry.uz*.176,yaw,.172,.172);
        add('housing',hx-entry.ux*.265,ly+.19,hz-entry.uz*.265,yaw,.43,.045,.19);
      }
      this.heads.push({edge:e,index});
    }
    const stops=new Set(nearby.map(e=>e.b).filter(n=>n.stop&&!n.signal&&local(n.x,n.z)));
    for(const n of stops){
      const each=[];
      for(const e of n.in){
        if(each.some(y=>Math.cos(e.yaw-y)>.9))continue;each.push(e.yaw);
        const w=roadWidth(e.road)/2+.35,x=n.x-e.uz*w-e.ux*2,z=n.z+e.ux*w-e.uz*2,y=this.city.roadElevation(e.road,x,z);
        add('post',x,y+1.42,z,0,.065,2.84,.065);
        add('stop',x-e.ux*.08,y+2.58,z-e.uz*.08,e.yaw+Math.PI,.88,.88);
      }
    }
    const marks=new Set(nearby.flatMap(e=>e.crosswalks||[]));
    for(const m of marks){
      if(!m.control||!local(...m.p))continue;
      const index=instances.walk.length;
      for(const [end,other] of [[m.a,m.b],[m.b,m.a]]){
        const yaw=Math.atan2(other[0]-end[0],other[1]-end[1]),ux=Math.sin(yaw),uz=Math.cos(yaw);
        const x=end[0]-ux*1.1+uz*1.2,z=end[1]-uz*1.1-ux*1.2,y=this.city.roadElevation(m.road,x,z);
        add('post',x,y+1.34,z,0,.065,2.68,.065);
        add('housing',x,y+2.5,z,yaw,.62,.44,.21);
        add('walk',x+ux*.11-uz*.14,y+2.5,z+uz*.11+ux*.14,yaw,.25,.31);
        add('hand',x+ux*.11+uz*.14,y+2.5,z+uz*.11-ux*.14,yaw,.25,.31);
      }
      this.crossings.push({mark:m,index});
    }
    this.batches={};
    for(const [key,matrices] of Object.entries(instances)){
      if(!matrices.length)continue;
      const mesh=new T.InstancedMesh(...this.assets[key],matrices.length);
      matrices.forEach((m,i)=>mesh.setMatrixAt(i,m));
      this.batches[key]=mesh;this.group.add(mesh);
    }
    this.scene.add(this.group);
  }
  update(sim,reset){
    if(reset||!this.center||Math.hypot(this.center[0]-sim.ego.x,this.center[1]-sim.ego.z)>65)this.rebuild(sim);
    const {lens,walk,hand}=this.batches;
    for(const h of this.heads){
      const state=signalState(h.edge,sim.signalTime);
      if(state===h.state)continue;h.state=state;
      colors.forEach((c,i)=>lens.setColorAt(h.index+i,this.color.setHex(c===state?lit[i]:dark[i])));
      lens.instanceColor.needsUpdate=true;
    }
    for(const c of this.crossings){
      const phase=pedestrianSignal(c.mark,sim.signalTime);
      const visible=phase==='clear'?(sim.elapsed%1<.5?'stop':'dark'):phase;
      if(visible===c.state)continue;c.state=visible;
      for(let i=c.index;i<c.index+2;i++){
        walk.setColorAt(i,this.color.setHex(visible==='walk'?0xfff9eb:0x1a1d1e));
        hand.setColorAt(i,this.color.setHex(visible==='stop'?0xff811f:0x221d18));
      }
      walk.instanceColor.needsUpdate=hand.instanceColor.needsUpdate=true;
    }
  }
}
