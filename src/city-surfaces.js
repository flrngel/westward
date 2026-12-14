import * as THREE from 'three';

// One material per streamed tile. Face-local UVs repeat inside individual atlas
// cells so a 150 m wall has the same size windows as a two-storey shop.
export const SURFACE = { plain: -1, brick: 0, stone: 1, glass: 2, shop: 3, roof: 4, asphalt: 5, concrete: 6, house: 7 };

function random(seed) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

function facade(ctx, style, rand) {
  const base = ['#d7c5b8', '#e5e0cf', '#b1c3c8', '#e3d9ca', '', '', '', '#e8e6dd'][style];
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, 256, 256);

  if (style === SURFACE.brick) {
    for (let y = 0; y < 256; y += 4) {
      for (let x = -9; x < 256; x += 14) {
        ctx.fillStyle = 'rgba(' + (rand() > 0.48 ? '255,241,215,' : '79,56,48,') + (0.07 + rand() * 0.13) + ')';
        ctx.fillRect(x + (y % 8 ? 7 : 0), y, 13, 3);
      }
    }
  } else if (style === SURFACE.house) {
    for (let y = 0; y < 256; y += 5) {
      ctx.fillStyle = '#c6c7bc';
      ctx.fillRect(0, y, 256, 1);
    }
  }

  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 4; col++) {
      const wide = style === SURFACE.glass || style === SURFACE.shop;
      const x = col * 64 + (wide ? 3 : 10);
      const y = row * 64 + (wide ? 4 : 9);
      const w = wide ? 58 : 44;
      const h = wide ? 55 : (style === SURFACE.house ? 36 : 43);
      if (style === SURFACE.stone) {
        ctx.fillStyle = '#b8b6aa';
        ctx.fillRect(col * 64, row * 64 + 56, 64, 2);
        ctx.fillRect(col * 64 + 2, row * 64, 2, 64);
      }
      ctx.fillStyle = style === SURFACE.glass ? '#87979c' : '#a3a199';
      ctx.fillRect(x - 3, y - 3, w + 6, h + 6);
      ctx.fillStyle = '#38454b';
      ctx.fillRect(x - 1, y - 1, w + 2, h + 2);
      const sky = ctx.createLinearGradient(x, y, x + w * 0.6, y + h);
      const tone = rand();
      sky.addColorStop(0, tone < 0.16 ? '#c8b99f' : tone < 0.54 ? '#9bb0bd' : '#829cac');
      sky.addColorStop(0.55, tone < 0.16 ? '#928974' : '#698391');
      sky.addColorStop(1, '#465d68');
      ctx.fillStyle = sky;
      ctx.fillRect(x + 1, y + 1, w - 2, h - 2);
      ctx.fillStyle = 'rgba(209,222,220,0.20)';
      ctx.fillRect(x + 2, y + 1, w - 4, h * (0.18 + rand() * 0.3));
      ctx.fillStyle = 'rgba(29,47,55,0.40)';
      for (let f = 0; f < 4; f++) {
        const sh = h * (0.1 + rand() * 0.22);
        ctx.fillRect(x + 1 + f * (w - 2) / 4, y + h - sh, (w - 2) / 4, sh);
      }
      ctx.fillStyle = style === SURFACE.glass ? '#a6b2b4' : '#dad7c9';
      ctx.fillRect(x + Math.floor(w / 2), y, 2, h);
      ctx.fillRect(x, y + Math.floor(h * 0.36), w, 2);
      if (style !== SURFACE.glass) {
        ctx.fillStyle = '#eeeadb';
        ctx.fillRect(x - 4, y + h + 1, w + 8, 3);
        ctx.fillStyle = '#b2a99b';
        ctx.fillRect(x - 3, y + h + 4, w + 6, 2);
      }
    }
  }
}

function makeAtlas() {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 2048;
  const ctx = canvas.getContext('2d');
  const rand = random(618);
  for (let style = 0; style < 8; style++) {
    ctx.save();
    ctx.translate(0, style * 256);
    if (style <= SURFACE.shop || style === SURFACE.house) {
      facade(ctx, style, rand);
    } else {
      ctx.fillStyle = ['#d2d2ce', '#e2dfd8', '#e5e1d6'][style - 4];
      ctx.fillRect(0, 0, 256, 256);
      for (let i = 0; i < 12000; i++) {
        ctx.fillStyle = rand() < 0.5 ? 'rgba(31,36,36,0.085)' : 'rgba(255,255,250,0.26)';
        ctx.fillRect(rand() * 256, rand() * 256, 1 + rand() * 2.5, 1.5);
      }
      if (style !== SURFACE.asphalt) {
        ctx.fillStyle = 'rgba(64,70,66,0.2)';
        const step = style === SURFACE.roof ? 64 : 128;
        for (let n = 0; n < 256; n += step) {
          ctx.fillRect(n, 0, 1.5, 256);
          ctx.fillRect(0, n, 256, 1.5);
        }
      }
    }
    ctx.restore();
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

export function createSurfaceMaterial(imagery) {
  const texture = makeAtlas();
  const detail = { value: 1 };
  const material = new THREE.MeshStandardMaterial({ map: texture, vertexColors: true, side: THREE.DoubleSide, roughness: 0.87 });
  material.onBeforeCompile = shader => {
    imagery.shader(shader);
    shader.uniforms.cityDetail = detail;
    shader.vertexShader = 'attribute float surface; varying float vCitySurface;\n' + shader.vertexShader;
    shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvCitySurface = surface;');
    shader.fragmentShader = 'uniform float cityDetail; varying float vCitySurface;\n' + shader.fragmentShader;
    shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>', `
      if (vCitySurface > -0.5 && cityDetail > 0.0) {
        vec2 tiledUV = fract(vMapUv) * 0.986 + 0.007;
        tiledUV.y = (7.0 - vCitySurface + tiledUV.y) / 8.0;
        vec2 dx = dFdx(vMapUv) * vec2(0.986, 0.986 / 8.0);
        vec2 dy = dFdy(vMapUv) * vec2(0.986, 0.986 / 8.0);
        vec4 texel = textureGrad(map, tiledUV, dx, dy);
        diffuseColor.rgb *= mix(vec3(1.0), texel.rgb, cityDetail);
        if(orthoOn>.5 && abs(vCitySurface-4.)<.1)diffuseColor.rgb=mix(diffuseColor.rgb,orthoColor(),.82);
      }`);
  };
  return { material, setDetail: (v) => { detail.value = v; }, dispose: () => { material.dispose(); texture.dispose(); } };
}

const colors = new Map();
function linearColor(hex) {
  if (!colors.has(hex)) colors.set(hex, new THREE.Color(hex));
  return colors.get(hex);
}

export class GeometryBatch {
  constructor() {
    this.pos = [];
    this.colors = [];
    this.uv = [];
    this.surfaces = [];
    this.normals = [];
    this.index = [];
  }

  face(verts, color, surface = -1, uv = null, indices = null) {
    const c = linearColor(color);
    const [a, b, d] = verts;
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = d[0] - a[0], vy = d[1] - a[1], vz = d[2] - a[2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const mag = Math.hypot(nx, ny, nz) || 1;
    nx /= mag; ny /= mag; nz /= mag;
    const offset = this.pos.length / 3;
    for (let i = 0; i < verts.length; i++) {
      const v = verts[i];
      this.pos.push(...v);
      this.colors.push(c.r, c.g, c.b);
      this.normals.push(nx, ny, nz);
      this.surfaces.push(surface);
      this.uv.push(...(uv ? uv[i] : [v[0] / 8, v[2] / 8]));
    }
    const triangles = indices ?? (verts.length === 4 ? [0, 1, 2, 2, 3, 0] : [0, 1, 2]);
    for (const i of triangles) this.index.push(offset + i);
  }

  box(x, y, z, w, h, d, color, yaw = 0) {
    const cos = Math.cos(yaw), sin = Math.sin(yaw);
    const corners = [[-w/2, -d/2], [w/2, -d/2], [w/2, d/2], [-w/2, d/2]]
      .map(([a,b]) => [x + a*cos - b*sin, y, z + a*sin + b*cos]);
    const top = corners.map(([a,b,c]) => [a, b + h, c]);
    this.face([top[3], top[2], top[1], top[0]], color);
    for (let i = 0; i < 4; i++) {
      const j = (i + 1) % 4;
      this.face([corners[i], top[i], top[j], corners[j]], color);
    }
  }

  mesh(material) {
    if (!this.index.length) return null;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.normals, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.colors, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(this.uv, 2));
    g.setAttribute('surface', new THREE.Float32BufferAttribute(this.surfaces, 1));
    g.setIndex(this.index);
    g.computeBoundingSphere();
    const mesh = new THREE.Mesh(g, material);
    mesh.receiveShadow = true;
    mesh.castShadow = true;
    return mesh;
  }
}
