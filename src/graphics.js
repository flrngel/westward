import * as T from 'three';
import { createCity } from './city.js';
import { createVehicle, animateVehicle } from './vehicles.js';
import {Splash} from './splash.js';
import { CAMERAS } from './rig.js';
import { radians, roadWidth, clamp } from './road-utils.js';
import { signalState } from './network.js';

const EXTERIOR_BODY=1;
const V = (x=0,y=0,z=0)=>new T.Vector3(x,y,z);
export class Graphics {
  constructor(canvas,data){
    this.canvas=canvas;
    this.renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'high-performance'});
    this.renderer.shadowMap.type=T.PCFShadowMap;this.renderer.shadowMap.autoUpdate=false;
    this.renderer.outputColorSpace=T.SRGBColorSpace;this.renderer.toneMapping=T.ACESFilmicToneMapping;
    this.scene=new T.Scene();this.splashEffect=new Splash(this.scene);
    this.underwaterFog=new T.FogExp2(0x21464a,.34);
    this.hemi=new T.HemisphereLight(0xe4f2fd,0xb59d81,1.65);
    this.sun=new T.DirectionalLight(0xffe3b6,2.8);this.sun.castShadow=true;
    this.sun.shadow.mapSize.set(2048,2048);this.sun.shadow.bias=-.00035;this.sun.shadow.normalBias=.12;
    Object.assign(this.sun.shadow.camera,{left:-145,right:145,top:145,bottom:-145,near:1,far:760});this.sun.shadow.camera.updateProjectionMatrix();
    this.scene.add(this.hemi,this.sun,this.sun.target);
    this.sky=new T.Mesh(new T.SphereGeometry(2300,30,12),new T.ShaderMaterial({side:T.BackSide,depthWrite:false,fog:false,
      uniforms:{horizon:{value:new T.Color()},zenith:{value:new T.Color()}},
      vertexShader:'varying vec3 vDir; void main(){vDir=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
      fragmentShader:`varying vec3 vDir; uniform vec3 horizon; uniform vec3 zenith;
      void main(){vec3 d=normalize(vDir);vec3 c=mix(horizon,zenith,pow(clamp(d.y,0.,1.),.48));float s=max(dot(d,normalize(vec3(-.45,.45,-.8))),0.);c+=vec3(.19,.12,.06)*pow(s,16.);gl_FragColor=vec4(c,1.);
      #include <colorspace_fragment>
      }`}));
    this.sky.renderOrder=-50;this.sky.frustumCulled=false;this.scene.add(this.sky);
    this.camera=new T.PerspectiveCamera(46,1,.25,4500);this.sensor=new T.PerspectiveCamera(55,16/9,.08,3200);
    this.overhead=new T.OrthographicCamera(-1,1,1,-1,.1,4500);
    this.fallCamera=new T.PerspectiveCamera(35,1,.1,4500);this.fallCamera.layers.enable(EXTERIOR_BODY);
    this.egoMesh=createVehicle('ego',0xff703e);
    this.egoMesh.traverse(part=>part.layers.set(EXTERIOR_BODY));
    this.overhead.layers.enable(EXTERIOR_BODY);
    this.sun.shadow.camera.layers.enable(EXTERIOR_BODY);
    this.scene.add(this.egoMesh);
    this.city=createCity(this.scene,data);this.models=new Map();this.signals=[];
    this.mode='top';this.azimuth=1.08;this.distance=98;this.tilt=.29;this.focus=null;
    this.quality='studio';this.weather='clear';this.selected=CAMERAS[0];this.sensorCache=new Map();
    this.generation=-1;
    const rain=new Float32Array(480*6);
    for(let i=0;i<rain.length;i+=6){const x=Math.random()*64-32,y=Math.random()*39,z=Math.random()*64-32;rain.set([x,y,z,x-.12,y-.9,z+.1],i);}
    const rg=new T.BufferGeometry();rg.setAttribute('position',new T.BufferAttribute(rain,3));
    this.rain=new T.LineSegments(rg,new T.LineBasicMaterial({color:0xc2d5df,transparent:true,opacity:.42}));this.scene.add(this.rain);
    this.configure('studio','clear');
  }
  configure(quality,weather){
    this.quality=quality;this.weather=weather;
    const settings={
      clear:[0xc4d2d4,0x86b5d1,0xffdfaf,2.8,1.65,1700],
      rain:[0x8c9eaa,0x61778d,0xc5d9e5,1.1,1.4,520],
      dusk:[0xe2a184,0x393d67,0xffa46e,1.6,.8,1100],
    }[weather];
    const [horizon,zenith,sun,intensity,ambient,far]=settings;
    this.sky.material.uniforms.horizon.value.setHex(horizon);this.sky.material.uniforms.zenith.value.setHex(zenith);
    this.scene.fog=new T.Fog(horizon,weather==='rain'?48:140,far);
    this.scene.background=new T.Color(horizon);this.hemi.intensity=ambient;
    this.sun.color.setHex(sun);this.sun.intensity=intensity;
    this.renderer.shadowMap.enabled=quality==='studio';this.renderer.shadowMap.needsUpdate=true;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio,quality==='studio'?1.65:1));this.rain.visible=weather==='rain';this.resize();
  }
  resize(){
    const w=this.canvas.clientWidth,h=this.canvas.clientHeight;
    if(!w||!h)return;
    this.renderer.setSize(w,h,false);this.camera.aspect=w/h;this.camera.updateProjectionMatrix();
    const halfHeight=20;
    this.overhead.top=halfHeight;this.overhead.bottom=-halfHeight;
    this.overhead.left=-halfHeight*w/h;this.overhead.right=halfHeight*w/h;
    this.overhead.updateProjectionMatrix();
  }
  update(sim){
    const e=sim.ego,reset=this.generation!==sim.generation;
    if(reset){this.generation=sim.generation;this.focus=null;for(const m of this.models.values())this.scene.remove(m);this.models.clear();}
    this.city.update(e.x,e.z,this.quality,sim.railGaps);
    this.splashEffect.update(sim.splash,sim.elapsed);this.waterLevel=sim.splash?.y;
    const pitch=(a)=>{
      const ux=Math.sin(a.yaw),uz=Math.cos(a.yaw);
      return -Math.atan2(this.city.roadElevation(a.edge.road,a.x+ux*1.4,a.z+uz*1.4)-this.city.roadElevation(a.edge.road,a.x-ux*1.4,a.z-uz*1.4),2.8);
    };
    this.egoMesh.position.set(e.x,e.y+.015,e.z);this.egoMesh.rotation.set(e.pitch,e.yaw,e.roll,'YXZ');animateVehicle(this.egoMesh,{...e,time:sim.elapsed});
    const ids=new Set();
    for(const a of sim.actors){
      let m=this.models.get(a.id);
      if(!m){m=createVehicle(a.kind,a.color);this.models.set(a.id,m);this.scene.add(m);}
      let tilt=a.edge?pitch(a):0,lift=.015;
      if(a.injury){
        const age=sim.elapsed-a.injury.at;
        if(a.injury.outcome==='stumble')tilt=.37*Math.sin(Math.PI*Math.min(1,age/.95)*2)*Math.exp(-2*age);
        else{
          const fall=Math.min(1,age/.48);
          tilt=1.53*fall*fall*(3-2*fall);lift+=.21*Math.sin(tilt);
        }
      }
      m.position.set(a.x,a.y+lift,a.z);m.rotation.set(tilt,a.yaw,0,'YXZ');
      animateVehicle(m,{...a,time:sim.elapsed});ids.add(a.id);
    }
    for(const [id,m] of this.models) if(!ids.has(id)){this.scene.remove(m);this.models.delete(id);}
    if(reset || !this.lightCenter || Math.hypot(this.lightCenter[0]-e.x,this.lightCenter[1]-e.z)>65)this.makeSignals(sim);
    for(const s of this.signals)s.bulb.material=this.bulbs[signalState(s.edge,sim.elapsed)];
    this.rain.position.set(e.x,e.y-((sim.elapsed*13)%8),e.z);this.sky.position.set(e.x,e.y,e.z);
    // Refresh after moving the casters, once for this display frame. All eight
    // camera renders reuse that same shadow map and vehicle pose.
    if(this.renderer.shadowMap.enabled){
      this.sun.position.set(e.x-155,e.y+225,e.z-135);
      this.sun.target.position.set(e.x,e.y,e.z);
      this.renderer.shadowMap.needsUpdate=true;
    }
    this.egoMesh.updateMatrixWorld(true);
  }
  makeSignals(sim){
    const e=sim.ego;this.lightCenter=[e.x,e.z];
    if(!this.signalGeometry){
      this.pole=new T.CylinderGeometry(.085,.11,5.1,6);this.housing=new T.BoxGeometry(.45,.9,.4);this.signalGeometry=new T.SphereGeometry(.15,8,6);
      this.steel=new T.MeshStandardMaterial({color:0x586267});this.case=new T.MeshStandardMaterial({color:0x262d2f});
      const sign=document.createElement('canvas');sign.width=sign.height=128;
      const ctx=sign.getContext('2d');ctx.fillStyle='#fff8e8';ctx.beginPath();
      for(let i=0;i<8;i++){const a=(i+.5)*Math.PI/4,x=64+Math.cos(a)*64,y=64+Math.sin(a)*64;if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y);}ctx.closePath();ctx.fill();
      ctx.fillStyle='#b82322';ctx.translate(64,64);ctx.scale(.91,.91);ctx.translate(-64,-64);ctx.fill();ctx.fillStyle='white';ctx.textAlign='center';ctx.font='bold 38px sans-serif';ctx.fillText('STOP',64,78);
      const texture=new T.CanvasTexture(sign);texture.colorSpace=T.SRGBColorSpace;
      this.stopFace=new T.PlaneGeometry(.88,.88);this.stopMat=new T.MeshStandardMaterial({map:texture,alphaTest:.5,side:T.DoubleSide});
      this.bulbs=Object.fromEntries(Object.entries({red:0xff4037,amber:0xffba32,green:0x48eea1}).map(([k,v])=>[k,new T.MeshBasicMaterial({color:v})]));
    }
    if(this.signalGroup)this.scene.remove(this.signalGroup);
    this.signalGroup=new T.Group();this.signals=[];
    const nodes=new Set(sim.net.nearby(e.x,e.z,2).map(s=>s.b).filter(n=>n.signal||n.stop));
    for(const n of nodes){
      if(Math.hypot(n.x-e.x,n.z-e.z)>210)continue;
      const each=[];
      for(const approach of n.in){
        if(each.some(y=>Math.cos(approach.yaw-y)>.9))continue;each.push(approach.yaw);
        const w=roadWidth(approach.road)/2+.35,x=n.x-approach.uz*w-approach.ux*2,z=n.z+approach.ux*w-approach.uz*2,y=this.city.roadElevation(approach.road,x,z);
        const post=new T.Mesh(this.pole,this.steel),box=new T.Mesh(this.housing,this.case),bulb=new T.Mesh(this.signalGeometry,this.bulbs.green);
        if(!n.signal){
          post.scale.set(.7,.56,.7);post.position.set(x,y+1.42,z);
          const sign=new T.Mesh(this.stopFace,this.stopMat);sign.position.set(x,y+2.58,z);sign.rotation.y=approach.yaw+Math.PI;
          this.signalGroup.add(post,sign);continue;
        }
        post.position.set(x,y+2.55,z);box.position.set(x,y+4.9,z);box.rotation.y=approach.yaw;
        bulb.position.set(x-approach.ux*.2,y+4.95,z-approach.uz*.2);this.signalGroup.add(post,box,bulb);this.signals.push({edge:approach,bulb});
      }
    }
    this.scene.add(this.signalGroup);
  }
  alignSensor(camera,spec,aspect){
    camera.aspect=aspect;camera.fov=2*Math.atan(Math.tan(spec.hfov*radians/2)/aspect)/radians;camera.updateProjectionMatrix();
    camera.position.copy(this.egoMesh.localToWorld(V(...spec.position)));
    const yaw=spec.yaw*radians,pitch=spec.pitch*radians;
    const dir=V(-Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch),Math.cos(yaw)*Math.cos(pitch)).applyQuaternion(this.egoMesh.quaternion);
    camera.up.set(0,1,0).applyQuaternion(this.egoMesh.quaternion);camera.lookAt(dir.add(camera.position));
  }
  render(camera){
    if(this.waterLevel===undefined||camera.position.y>=this.waterLevel){this.renderer.render(this.scene,camera);return;}
    const {fog,background}=this.scene;
    this.scene.fog=this.underwaterFog;this.scene.background=this.underwaterFog.color;this.sky.visible=false;
    try{this.renderer.render(this.scene,camera);}
    finally{this.sky.visible=true;this.scene.fog=fog;this.scene.background=background;}
  }
  draw(sim){
    const e=sim.ego;
    const camera=this.mode==='top'?(sim.fall?this.fallCamera:this.overhead):this.camera;
    if(this.mode==='orbit')this.camera.layers.enable(EXTERIOR_BODY);
    else this.camera.layers.disable(EXTERIOR_BODY);
    if(this.mode==='top'){
      camera.up.set(Math.sin(e.yaw),0,Math.cos(e.yaw));
      let altitude=e.y+100;
      if(sim.fall){
        // Hold the observer at takeoff height. The car stays centered and
        // becomes visibly smaller as it drops away from the bridge deck.
        altitude=sim.fall.from+65;
        camera.aspect=this.canvas.clientWidth/this.canvas.clientHeight;
        camera.fov=2*Math.atan(this.overhead.top/(this.overhead.zoom*65))/radians;camera.updateProjectionMatrix();
      }
      camera.position.set(e.x,altitude,e.z);
      camera.lookAt(e.x,e.y,e.z);
      this.focus=null;
    }else if(this.mode==='orbit'){
      const dest=V(e.x,e.y+3.4,e.z);
      if(!this.focus)this.focus=dest;else this.focus.lerp(dest,.28);
      camera.up.set(0,1,0);camera.fov=43;camera.updateProjectionMatrix();
      camera.position.copy(this.focus).add(V(Math.sin(this.azimuth)*Math.cos(this.tilt),Math.sin(this.tilt),Math.cos(this.azimuth)*Math.cos(this.tilt)).multiplyScalar(this.distance));
      camera.position.y=Math.max(this.city.elevation(camera.position.x,camera.position.z)+3,camera.position.y);
      camera.lookAt(this.focus);
    }else this.alignSensor(camera,this.selected,this.canvas.clientWidth/this.canvas.clientHeight);
    this.renderer.setRenderTarget(null);this.render(camera);
    const p=V(e.x,e.y+1.65,e.z).project(camera);return [(p.x+1)/2,(1-p.y)/2];
  }
  // Only mounted cameras enter the capture path. The human camera and DOM overlays never enter this render target.
  capture(id,width=320,height=180){
    const spec=CAMERAS.find(c=>c.id===id);if(!spec)throw Error('Unknown vehicle camera');
    const key=width+'x'+height;
    let cache=this.sensorCache.get(key);
    if(!cache){
      const target=new T.WebGLRenderTarget(width,height,{colorSpace:T.SRGBColorSpace});
      const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
      const ctx=canvas.getContext('2d'),pixels=new Uint8Array(width*height*4),img=ctx.createImageData(width,height);
      cache={target,canvas,ctx,pixels,img};this.sensorCache.set(key,cache);
    }
    const {target,canvas,ctx,pixels,img}=cache;
    this.alignSensor(this.sensor,spec,width/height);
    try{
      this.renderer.setRenderTarget(target);this.render(this.sensor);this.renderer.readRenderTargetPixels(target,0,0,width,height,pixels);
    }finally{this.renderer.setRenderTarget(null);}
    const stride=width*4;
    for(let y=0;y<height;y++)img.data.set(pixels.subarray((height-y-1)*stride,(height-y)*stride),y*stride);
    ctx.putImageData(img,0,0);return canvas;
  }
  zoomView(factor){
    if(this.mode==='sensor')this.mode='top';
    if(this.mode==='top'){
      this.overhead.zoom=clamp(this.overhead.zoom/factor,.22,3.5);
      this.overhead.updateProjectionMatrix();
    }else this.distance=clamp(this.distance*factor,12,290);
  }
  attachOrbit(target){
    let drag=null;
    target.addEventListener('pointerdown',ev=>{
      if(this.mode==='sensor'||ev.button!==0)return;
      drag=[ev.clientX,ev.clientY];target.setPointerCapture(ev.pointerId);
    });
    target.addEventListener('pointermove',ev=>{
      if(!drag||this.mode==='sensor')return;
      const dx=ev.clientX-drag[0],dy=ev.clientY-drag[1];
      if(this.mode==='top' && Math.hypot(dx,dy)<6)return;
      this.mode='orbit';this.azimuth-=dx*.009;this.tilt=clamp(this.tilt+dy*.008,.10,1.53);
      drag=[ev.clientX,ev.clientY];
    });
    target.addEventListener('lostpointercapture',()=>drag=null);
    target.addEventListener('wheel',ev=>{
      if(this.mode==='sensor')return;
      ev.preventDefault();this.zoomView(Math.exp(ev.deltaY*.0015));
    },{passive:false});
  }
}
