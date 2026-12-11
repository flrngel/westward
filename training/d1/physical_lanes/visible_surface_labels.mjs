// Detached labels for the materials actually visible through an unchanged mounted camera.
import * as T from 'three';
import {CAMERAS} from '../../../src/rig.js';

export const cameras=['front-main','front-wide','front-narrow','rear','left-repeater','left-pillar','right-pillar','right-repeater'];

export function makeSurfaceLabeler(g){
  const width=320,height=180,pixels=new Uint8Array(width*height*4);
  const target=new T.WebGLRenderTarget(width,height,{minFilter:T.NearestFilter,magFilter:T.NearestFilter,depthBuffer:true,samples:0});
  target.texture.colorSpace=T.NoColorSpace;
  const canvas=document.createElement('canvas');canvas.width=4*width;canvas.height=2*height;
  const ctx=canvas.getContext('2d',{alpha:false}),tile=ctx.createImageData(width,height);
  const mat=new T.ShaderMaterial({
    side:T.DoubleSide,toneMapped:false,fog:false,blending:T.NoBlending,
    uniforms:{line:{value:new T.Color(0xe0ded1)},stop:{value:new T.Color(0xf5f2e7)},yellow:{value:new T.Color(0xeac369)}},
    vertexShader:`attribute float surface; attribute vec3 color; varying float style; varying vec3 rgb; varying float metricDepth;
    void main(){style=surface;rgb=color;vec4 v=vec4(position,1.);
    #ifdef USE_INSTANCING
    v=instanceMatrix*v;
    #endif
    vec4 eye=modelViewMatrix*v;metricDepth=-eye.z;gl_Position=projectionMatrix*eye;}`,
    fragmentShader:`varying float style; varying vec3 rgb; varying float metricDepth;uniform vec3 line;uniform vec3 stop;uniform vec3 yellow;
    void main(){float k=0.;
      if(abs(style-5.)<.01)k=48.;
      else if(abs(style-6.)<.01)k=96.;
      else if(abs(style+1.)<.01&&min(distance(rgb,line),distance(rgb,stop))<.0002)k=144.;
      else if(abs(style+1.)<.01&&distance(rgb,yellow)<.0002)k=192.;
      float cm=clamp(floor(metricDepth*100.+.5),0.,65535.);gl_FragColor=vec4(k,floor(cm/256.),mod(cm,256.),255.)/255.;}`
  });
  mat.defaultAttributeValues={...mat.defaultAttributeValues,surface:[-32],color:[0,0,0]};
  return {
    capture(){
      const r=g.renderer,s=g.scene,cam=g.sensor,old={target:r.getRenderTarget(),viewport:r.getViewport(new T.Vector4()),
        scissor:r.getScissor(new T.Vector4()),test:r.getScissorTest(),clear:r.getClearColor(new T.Color()),alpha:r.getClearAlpha(),
        material:s.overrideMaterial,background:s.background,shadows:r.shadowMap.autoUpdate};
      try{
        r.setRenderTarget(target);r.setViewport(0,0,width,height);r.setScissorTest(false);r.setClearColor(0,1);
        r.shadowMap.autoUpdate=false;s.background=null;s.overrideMaterial=mat;
        for(const [i,id] of cameras.entries()){
          const spec=CAMERAS.find(a=>a.id===id);g.alignSensor(cam,spec,width/height);
          r.clear();r.render(s,cam);r.readRenderTargetPixels(target,0,0,width,height,pixels);
          for(let y=0;y<height;y++)tile.data.set(pixels.subarray((height-1-y)*width*4,(height-y)*width*4),y*width*4);
          ctx.putImageData(tile,(i%4)*width,Math.floor(i/4)*height);
        }
        return canvas.toDataURL('image/png').split(',')[1];
      }finally{
        s.overrideMaterial=old.material;s.background=old.background;r.shadowMap.autoUpdate=old.shadows;
        r.setRenderTarget(old.target);r.setViewport(old.viewport);r.setScissor(old.scissor);r.setScissorTest(old.test);r.setClearColor(old.clear,old.alpha);
      }
    },
    dispose(){target.dispose();mat.dispose();canvas.width=1;canvas.height=1;}
  };
}
