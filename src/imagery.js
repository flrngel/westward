import {TextureLoader,SRGBColorSpace} from 'three';

// The image grids use the same local metre projection as road geometry.
export function aerialImagery(){
  const loader=new TextureLoader();
  const enabled={value:0},metro={value:null},center={value:null};
  const murray={value:null},westReady={value:0};
  let ready=0,studio=true;
  const update=()=>{enabled.value=studio&&ready===2?1:0;};
  const load=(uniform,url)=>{
    uniform.value=loader.load(url,()=>{ready++;update();});
    uniform.value.colorSpace=SRGBColorSpace;uniform.value.anisotropy=4;
  };
  load(metro,'/data/ortho-metro.webp');load(center,'/data/ortho-center.webp');
  function shader(s){
    Object.assign(s.uniforms,{orthoOn:enabled,orthoMetro:metro,orthoCenter:center,orthoMurray:murray,orthoWestOn:westReady});
    s.vertexShader='varying vec2 vMapXZ;\n'+s.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nvMapXZ = position.xz;');
    s.fragmentShader=`varying vec2 vMapXZ;
uniform sampler2D orthoMetro;
uniform sampler2D orthoCenter;
uniform sampler2D orthoMurray;
uniform float orthoWestOn;
uniform float orthoOn;
vec3 orthoColor(){
  vec2 p=(vMapXZ-vec2(-11920.,-2960.))/vec2(14320.,8560.);
  vec2 c=(vMapXZ-vec2(-1850.,-2180.))/4200.;
  vec2 edge=min(c,1.-c);
  float mixIn=smoothstep(0.,.018,min(edge.x,edge.y));
  vec3 base=mix(texture2D(orthoMetro,vec2(p.x,1.-p.y)).rgb,texture2D(orthoCenter,vec2(c.x,1.-c.y)).rgb,mixIn);
  vec2 w=(vMapXZ-vec2(-11800.,-280.))/2048.;
  float border=min(min(w.x,1.-w.x),min(w.y,1.-w.y));
  if(orthoWestOn>.5 && border>0.)base=mix(base,texture2D(orthoMurray,vec2(w.x,1.-w.y)).rgb,smoothstep(0.,.025,border));
  return base;
}
`+s.fragmentShader;
  }
  function releaseWest(){
    westReady.value=0;murray.value?.dispose();murray.value=null;
  }
  function setStudio(value,x,z){
    studio=value;update();
    const distance=Math.max(-11800-x,x+9752,-280-z,z-1768);
    if(!studio||distance>1450){releaseWest();return;}
    if(distance>1000||murray.value)return;
    const tile=loader.load('/data/ortho-murray.webp',()=>{
      if(murray.value===tile)westReady.value=1;
    },undefined,()=>{if(murray.value===tile)releaseWest();});
    tile.colorSpace=SRGBColorSpace;tile.anisotropy=4;murray.value=tile;
  }
  return {shader,setStudio,dispose(){releaseWest();metro.value.dispose();center.value.dispose();}};
}
