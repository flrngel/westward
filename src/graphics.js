import * as T from 'three';
import { createCity } from './city.js';
import { createVehicle, animateVehicle, showFall } from './vehicles.js';
import {Splash} from './splash.js';
import { CAMERAS } from './rig.js';
import { radians, clamp } from './road-utils.js';
import {StreetSignals} from './street-signals.js';

const EXTERIOR_BODY=1;
const V = (x=0,y=0,z=0)=>new T.Vector3(x,y,z);
export class Graphics {
  constructor(canvas,data,initialQuality='studio'){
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
    this.city=createCity(this.scene,data);this.models=new Map();this.streetSignals=new StreetSignals(this.scene,this.city);
    this.mode='top';this.azimuth=1.08;this.distance=98;this.tilt=.29;this.focus=null;
    this.quality='studio';this.weather='clear';this.selected=CAMERAS[0];this.sensorCache=new Map();
    this.generation=-1;
    const rain=new Float32Array(480*6);
    let weatherSeed=2039;
    const weatherRandom=()=>{weatherSeed=(Math.imul(weatherSeed,1664525)+1013904223)>>>0;return weatherSeed/4294967296;};
    for(let i=0;i<rain.length;i+=6){const x=weatherRandom()*64-32,y=weatherRandom()*39,z=weatherRandom()*64-32;rain.set([x,y,z,x-.12,y-.9,z+.1],i);}
    const rg=new T.BufferGeometry();rg.setAttribute('position',new T.BufferAttribute(rain,3));
    this.rain=new T.LineSegments(rg,new T.LineBasicMaterial({color:0xc2d5df,transparent:true,opacity:.42}));this.scene.add(this.rain);
    this.configure(initialQuality,'clear');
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
    const bikePitch=(a)=>{
      const ux=Math.sin(a.yaw),uz=Math.cos(a.yaw);
      return -Math.atan2(this.city.roadElevation(a.edge.road,a.x+ux*1.4,a.z+uz*1.4)-this.city.roadElevation(a.edge.road,a.x-ux*1.4,a.z-uz*1.4),2.8);
    };
    this.egoMesh.position.set(e.x,e.y+.015,e.z);this.egoMesh.rotation.set(e.pitch,e.yaw,e.roll,'YXZ');animateVehicle(this.egoMesh,{...e,time:sim.elapsed});
    const ids=new Set();
    for(const a of sim.actors){
      let m=this.models.get(a.id);
      if(!m){m=createVehicle(a.kind,a.color);this.models.set(a.id,m);this.scene.add(m);}
      ids.add(a.id);
      if(a.injury?.body){showFall(m,a);continue;}
      let pitchAngle=a.kind==='bike'?bikePitch(a):(a.pitch??0),roll=a.roll??0;
      if(a.injury){
        const age=sim.elapsed-a.injury.at;
        const sway=.37*Math.sin(Math.PI*Math.min(1,age/.95)*2)*Math.exp(-2*age);
        if(a.kind==='bike')roll=sway;else pitchAngle=sway;
      }
      m.position.set(a.x,a.y+.015,a.z);m.rotation.set(pitchAngle,a.yaw,roll,'YXZ');
      animateVehicle(m,{...a,time:sim.elapsed});
    }
    for(const [id,m] of this.models) if(!ids.has(id)){this.scene.remove(m);this.models.delete(id);}
    this.streetSignals.update(sim,reset);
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
