import {Matrix4,Quaternion,Vector3,Group} from 'three';
import {Parts,mesh} from './vehicle-geometry.js';

const geometry=new Map();
const right=new Vector3(),up=new Vector3(),forward=new Vector3(),hips=new Vector3(),shoulders=new Vector3();
const basis=new Matrix4(),rotation=new Quaternion(),vertical=new Vector3(0,1,0);
const skin='#b88667',trousers='#39444b';
function part(key,build){
  if(!geometry.has(key)){const p=new Parts();build(p);geometry.set(key,p.bake());}
  return mesh(geometry.get(key));
}
function orientation(x,y){
  forward.crossVectors(x,y).normalize();right.crossVectors(y,forward).normalize();up.copy(y).normalize();
  return rotation.setFromRotationMatrix(basis.makeBasis(right,up,forward));
}
function limb(color,radius,shoe=false){
  return part([color,radius,shoe].join('/'),p=>{
    p.rod(color,[0,0,0],[0,1,0],radius);
    p.oval(color,0,0,0,radius,.075,radius);
    p.oval(shoe?'#3e4141':color,0,1,0,radius*1.03,.10,shoe ? 0.125:radius);
  });
}
export function createFallView(color,frame){
  const group=new Group(),cyclist=Boolean(frame),parts=[];
  const torso=part('torso/'+color,p=>{
    p.oval(color,0,.54,0,.209,.60,.131);
    p.oval(trousers,0,.018,-.002,.18,.24,.123);
  });
  const head=part('head/'+cyclist,p=>{
    p.oval(skin,0,0,.012,.112,.145,.115);
    p.oval(cyclist?'#e0dfcd':'#514537',0,.096,cyclist ? 0.008:-.012,cyclist ? 0.133:.114,.075,cyclist ? 0.16:.116);
  });
  for(const s of ['L','R']){
    for(const [a,b,tint,r,shoe] of [
      ['shoulder','elbow',color,.074],['elbow','wrist',skin,.052],
      ['hip','knee',trousers,.082],['knee','ankle',cyclist?skin:trousers,.063,true]
    ]){
      const segment=limb(tint,r,shoe);group.add(segment);parts.push([segment,a+s,b+s]);
    }
  }
  group.add(torso,head);if(frame)group.add(frame);
  return {group,update(injury){
    const nodes=injury.body.points;
    hips.lerpVectors(nodes.hipL.p,nodes.hipR.p,.5);
    shoulders.lerpVectors(nodes.shoulderL.p,nodes.shoulderR.p,.5);
    up.subVectors(shoulders,hips);const height=up.length();right.subVectors(nodes.shoulderR.p,nodes.shoulderL.p);
    torso.quaternion.copy(orientation(right,up));torso.position.copy(hips);torso.scale.y=height;
    head.position.copy(nodes.head.p);head.quaternion.copy(torso.quaternion);
    for(const [segment,a,b] of parts){
      segment.position.copy(nodes[a].p);
      up.subVectors(nodes[b].p,nodes[a].p);segment.scale.y=up.length();
      segment.quaternion.setFromUnitVectors(vertical,up.normalize());
    }
    if(frame){
      const bike=injury.bicycle.points;
      forward.subVectors(bike.frontHub.p,bike.rearHub.p).normalize();
      right.subVectors(bike.rightGrip.p,bike.leftGrip.p).normalize();
      up.crossVectors(forward,right).normalize();right.crossVectors(up,forward).normalize();
      frame.quaternion.setFromRotationMatrix(basis.makeBasis(right,up,forward));
      frame.position.lerpVectors(bike.frontHub.p,bike.rearHub.p,.5).addScaledVector(up,-.333);
    }
  }};
}
