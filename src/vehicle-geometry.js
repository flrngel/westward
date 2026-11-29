import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

const cube = new T.BoxGeometry();
const oval = new T.SphereGeometry(1, 12, 8);
const cylinder = new T.CylinderGeometry(1, 1, 1, 14);
const tire = new T.CylinderGeometry(1, 1, 1, 20);
const rotationX = new T.Quaternion().setFromAxisAngle(new T.Vector3(0, 0, 1), Math.PI / 2);
const upwards = new T.Vector3(0, 1, 0);
const identity = new T.Quaternion();

export const bodyMaterial = new T.MeshStandardMaterial({
  vertexColors: true, roughness: 0.59, metalness: 0.12
});

export function mesh(geometry, material = bodyMaterial) {
  const result = new T.Mesh(geometry, material);
  result.castShadow = true;
  result.receiveShadow = true;
  return result;
}

// Flatten all trim and panels into a single draw call for passing vehicles.
export class Parts {
  constructor() { this.parts = []; }

  add(source, color, position = [0, 0, 0], scale = [1, 1, 1], rotation = identity) {
    const geometry = source.index ? source.toNonIndexed() : source.clone();
    geometry.deleteAttribute('uv');
    const transform = new T.Matrix4().compose(new T.Vector3(...position), rotation, new T.Vector3(...scale));
    geometry.applyMatrix4(transform);
    const paint = new T.Color(color);
    const count = geometry.getAttribute('position').count;
    const rgb = new Float32Array(3 * count);
    for (let i = 0; i < count; i++) paint.toArray(rgb, i * 3);
    geometry.setAttribute('color', new T.BufferAttribute(rgb, 3));
    this.parts.push(geometry);
  }

  box(color, x, y, z, w, h, l) { this.add(cube, color, [x,y,z], [w,h,l]); }
  oval(color, x, y, z, w, h, l) { this.add(oval, color, [x,y,z], [w,h,l]); }
  disc(color, x, y, z, r, width) { this.add(tire, color, [x,y,z], [r,width,r], rotationX); }

  rod(color, a, b, r) {
    const start = new T.Vector3(...a);
    const delta = new T.Vector3(...b).sub(start);
    const length = delta.length();
    const mid = start.addScaledVector(delta, 0.5);
    const q = new T.Quaternion().setFromUnitVectors(upwards, delta.normalize());
    this.add(cylinder, color, mid.toArray(), [r,length,r], q);
  }

  panel(color, points) {
    const g = new T.BufferGeometry();
    const p = points.flatMap((_, i) => i < 2 ? [] : [...points[0], ...points[i-1], ...points[i]]);
    g.setAttribute('position', new T.Float32BufferAttribute(p, 3));
    g.computeVertexNormals();
    this.add(g, color);
    g.dispose();
  }

  // Each station is [z, half-width, bottom, shoulder, crown].
  shell(color, stations) {
    const rings = stations.map(([z,w,b,s,t]) => [
      [-0.81*w,b,z],[0.81*w,b,z],[w,b+(s-b)*0.24,z],[w,s,z],
      [0.9*w,t-0.026,z],[0.64*w,t,z],[-0.64*w,t,z],[-0.9*w,t-0.026,z],[-w,s,z],[-w,b+(s-b)*0.24,z]
    ]);
    const verts = rings.flat(1);
    const n = rings[0].length;
    const indices = [];
    for (let j = 0; j < rings.length-1; j++) {
      for (let k = 0; k < n; k++) {
        const a = n*j+k, b = n*j+(k+1)%n;
        indices.push(a,b,b+n, a,b+n,a+n);
      }
    }
    for (let k = 1; k < n-1; k++) {
      const front = (rings.length-1)*n;
      indices.push(0,k+1,k, front,front+k,front+k+1);
    }
    const g = new T.BufferGeometry();
    g.setAttribute('position', new T.Float32BufferAttribute(verts.flat(), 3));
    g.setIndex(indices);
    g.computeVertexNormals();
    this.add(g, color);
    g.dispose();
  }

  bake() {
    const merged = mergeGeometries(this.parts);
    this.parts.forEach(part => part.dispose());
    merged.computeBoundingSphere();
    return merged;
  }
}
