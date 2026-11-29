import {TextureLoader,SRGBColorSpace} from 'three';

// Both exports use an unrotated geographic grid matching the local metre projection.
export function aerialImagery(){
  const loader=new TextureLoader();
  const enabled={value:0},metro={value:null},center={value:null};
  let ready=0,studio=true;
  const update=()=>{enabled.value=studio&&ready===2?1:0;};
  const load=(uniform,url)=>{
    uniform.value=loader.load(url,()=>{ready++;update();});
    uniform.value.colorSpace=SRGBColorSpace;uniform.value.anisotropy=4;
  };
  load(metro,'/data/ortho-metro.webp');load(center,'/data/ortho-center.webp');
  function shader(s){
    Object.assign(s.uniforms,{orthoOn:enabled,orthoMetro:metro,orthoCenter:center});
    s.vertexShader='varying vec2 vMapXZ;\n'+s.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nvMapXZ = position.xz;');
    s.fragmentShader=`varying vec2 vMapXZ;
uniform sampler2D orthoMetro;
uniform sampler2D orthoCenter;
uniform float orthoOn;
vec3 orthoColor(){
  vec2 p=(vMapXZ-vec2(-11920.,-2960.))/vec2(14320.,8560.);
  vec2 c=(vMapXZ-vec2(-1850.,-2180.))/4200.;
  vec2 edge=min(c,1.-c);
  float mixIn=smoothstep(0.,.018,min(edge.x,edge.y));
  return mix(texture2D(orthoMetro,vec2(p.x,1.-p.y)).rgb,texture2D(orthoCenter,vec2(c.x,1.-c.y)).rgb,mixIn);
}
`+s.fragmentShader;
  }
  return {shader,setStudio(v){studio=v;update();},dispose(){metro.value.dispose();center.value.dispose();}};
}
