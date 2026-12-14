import * as T from 'three';

// One reusable particle burst and two wavefronts, advanced by simulation time.
export class Splash{
  constructor(scene){
    this.group=new T.Group();this.group.visible=false;scene.add(this.group);
    this.rings=[0,1].map(()=>{
      const ring=new T.Mesh(new T.RingGeometry(.94,1,64),new T.MeshBasicMaterial({color:0xd3edea,transparent:true,depthWrite:false,side:T.DoubleSide}));
      ring.rotation.x=-Math.PI/2;this.group.add(ring);return ring;
    });
    this.drops=new T.InstancedMesh(new T.IcosahedronGeometry(.10,0),new T.MeshBasicMaterial({color:0xc2e4e1,transparent:true,opacity:.83,depthWrite:false}),60);
    this.drops.frustumCulled=false;this.group.add(this.drops);this.pose=new T.Object3D();
  }
  update(splash,time){
    const age=splash?time-splash.at:Infinity;
    this.group.visible=age>=0&&age<3.6;
    if(!this.group.visible)return;
    this.group.position.set(splash.x,splash.y+.08,splash.z);
    this.rings.forEach((ring,i)=>{
      const t=age-i*.22;ring.visible=t>=0;
      if(t<0)return;
      ring.scale.setScalar(.65+Math.sqrt(t)*4.4*splash.strength);
      ring.material.opacity=.8*Math.max(0,1-t/3.3);
    });
    for(let i=0;i<this.drops.count;i++){
      const t=Math.max(0,age-(i%5)*.018),angle=i*2.39996;
      const radial=(1.4+(i%9)*.37)*splash.strength;
      const y=(3.6+(i%7)*.62)*splash.strength*t-5.8*t*t;
      this.pose.position.set(Math.cos(angle)*(.5+radial*t),Math.max(.01,y),Math.sin(angle)*(.8+radial*t));
      const size=y>0?1:0;this.pose.scale.set(size,size*(1.7+(i%3)*.4),size);
      this.pose.updateMatrix();this.drops.setMatrixAt(i,this.pose.matrix);
    }
    this.drops.instanceMatrix.needsUpdate=true;
  }
}

// Browser audio is armed by the first real keyboard or pointer gesture.
export function splashAudio(){
  let audio;
  function arm(){
    const Context=window.AudioContext||window.webkitAudioContext;
    if(!Context)return;
    audio??=new Context();
    if(audio.state==='suspended')audio.resume().catch(()=>{});
  }
  document.addEventListener('keydown',arm,{once:true});
  document.addEventListener('pointerdown',arm,{once:true});
  window.addEventListener('pagehide',()=>audio?.close().catch(()=>{}),{once:true});
  return strength=>{
    if(audio?.state!=='running')return;
    const now=audio.currentTime,length=.8,buffer=audio.createBuffer(1,Math.ceil(audio.sampleRate*length),audio.sampleRate);
    const samples=buffer.getChannelData(0);
    for(let i=0;i<samples.length;i++)samples[i]=(Math.random()*2-1)*Math.exp(-4*i/samples.length);
    const src=audio.createBufferSource(),filter=audio.createBiquadFilter(),gain=audio.createGain();
    src.buffer=buffer;filter.type='lowpass';filter.frequency.setValueAtTime(2500,now);filter.frequency.exponentialRampToValueAtTime(170,now+length);
    gain.gain.setValueAtTime(.001,now);gain.gain.linearRampToValueAtTime(.32*strength,now+.025);gain.gain.exponentialRampToValueAtTime(.001,now+length);
    src.connect(filter).connect(gain).connect(audio.destination);src.onended=()=>{src.disconnect();filter.disconnect();gain.disconnect();};src.start();
  };
}
