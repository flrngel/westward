import {vehicleProfiles as profiles} from './vehicle-contact.js';
import * as T from 'three';
import {frontWheelAngle} from './steering.js';
import {createFallView} from './fall-view.js';
import { Parts, mesh } from './vehicle-geometry.js';

const rubber = '#20272d';
const lower = '#323b42';
const glass = '#354955';
const alloy = '#a6b2b6';
const lampWhite = '#f0f5ed';
const skin = '#b88667';
const paintCache = new Map();
const wheelCache = new Map();
const brakeLight = new T.MeshBasicMaterial({ color: '#ff3330', toneMapped:false });
const turnLight = new T.MeshBasicMaterial({ color: '#ffbd48' });


function makeWheel(parts, x, y, z, radius, side, detailed) {
  const w = radius * 0.64;
  parts.disc(rubber, x,y,z,radius,w);
  const face = x + side * (w/2 + 0.003);
  parts.disc(lower, face,y,z,radius*0.74,0.012);
  parts.disc(detailed ? '#616b70' : alloy, face+side*0.01,y,z,radius*0.56,0.012);
  if (!detailed) return;
  const at = face+side*0.023;
  for (let i=0;i<7;i++) {
    const a = i * Math.PI * 2/7;
    parts.rod(alloy, [at,y+0.10*radius*Math.sin(a),z+0.10*radius*Math.cos(a)],
      [at,y+0.68*radius*Math.sin(a+0.16),z+0.68*radius*Math.cos(a+0.16)], radius*0.067);
  }
  parts.disc('#bdc5c5', at+side*0.004,y,z,radius*0.18,0.016);
}

function carShell(p, color, isEgo) {
  p.shell(color, [
    [-2.31,0.69,0.39,0.65,0.83],[-2.18,0.88,0.27,0.77,0.93],
    [-1.68,0.93,0.24,0.84,0.98],[-0.73,0.915,0.23,0.88,0.975],
    [0.58,0.925,0.23,0.85,0.96],[1.37,0.934,0.25,0.79,0.915],
    [2.05,0.88,0.29,0.67,0.79],[2.325,0.7,0.39,0.57,0.69]
  ]);
  // Continuous raked fastback: roof glazing and both windscreens follow the same profile.
  p.shell(glass, [
    [-1.66,0.73,0.92,0.95,0.98],[-1.32,0.755,0.92,1.035,1.15],
    [-0.72,0.79,0.93,1.195,1.385],[-0.2,0.795,0.94,1.245,1.445],
    [0.26,0.785,0.93,1.23,1.42],[0.55,0.77,0.925,1.15,1.333],
    [1.02,0.755,0.90,0.995,1.015],[1.10,0.74,0.9,0.94,0.96]
  ]);
  // A contrasting satin roof is visible from above under diffuse sky.
  p.shell(isEgo ? '#50626a' : '#485962', [
    [-0.79,0.60,1.34,1.354,1.377],[-0.3,0.66,1.4,1.426,1.45],
    [0.22,0.66,1.397,1.408,1.432],[0.36,0.61,1.375,1.39,1.405]
  ]);
  for (const s of [-1,1]) {
    const side = path => path.map(([x,y,z]) => [s*x,y,z]);
    const seam = (c, path, r) => {
      const points = side(path);
      for (let i=1;i<points.length;i++) p.rod(c,points[i-1],points[i],r);
    };
    seam(color, [[0.76,0.99,-1.43],[0.73,1.24,-0.99],[0.70,1.378,-0.69],[0.70,1.44,-0.23],
      [0.69,1.42,0.25],[0.73,1.315,0.56],[0.775,0.969,1.04]],0.024);
    seam(lower, [[0.81,0.96,-0.19],[0.794,1.22,-0.18],[0.72,1.421,-0.13]],0.022);
    seam('#90999b', [[0.766,0.975,-1.49],[0.807,0.975,-0.6],[0.807,0.971,0.57],[0.769,0.967,1.03]],0.013);
    p.box(lower,s*0.921,0.345,-0.03,0.023,0.075,2.18);
    p.box('#454c50',s*0.924,0.824,0.13,0.025,0.033,0.154);
    p.box('#454c50',s*0.926,0.818,-0.91,0.026,0.033,0.147);
    p.rod(lower, [s*0.823,0.992,0.705],[s*0.99,1.025,0.73],0.039);
    p.oval(color,s*1.009,1.058,0.725,0.111,0.062,0.145);
    p.oval('#81939c',s*1.015,1.055,0.635,0.087,0.042,0.034);
    // Swept daytime-running lamps and horizontal rear lenses.
    seam(lampWhite, [[0.53,0.704,2.287],[0.755,0.747,2.166],[0.845,0.79,1.986]],0.027);
    seam('#9a302e', [[0.48,0.815,-2.31],[0.687,0.826,-2.273],[0.844,0.84,-2.17],
      [0.898,0.854,-1.963]],0.042);
    // Recesses and reflectors on the outer bumper.
    p.box('#923c37',s*0.70,0.439,-2.266,0.18,0.032,0.027);
  }
  p.box(lower,0,0.425,2.311,0.94,0.098,0.055);
  p.box('#43505a',0,0.4,-2.28,1.17,0.105,0.06);
  p.box('#c9d2c9',0,0.642,-2.318,0.325,0.155,0.025);
  p.box('#668496',0,0.701,-2.336,0.308,0.027,0.016);
}

function vanShell(p, color) {
  p.shell(color, [
    [-2.8,0.91,0.35,2.06,2.18],[-2.61,0.99,0.27,2.12,2.24],
    [0.65,1.0,0.28,2.12,2.24],[1.23,0.98,0.28,1.82,2.07],
    [1.94,0.97,0.31,1.2,1.37],[2.59,0.94,0.36,1.08,1.17],[2.8,0.84,0.42,0.91,1.06]
  ]);
  p.panel(glass,[[-0.88,1.37,1.982],[0.88,1.37,1.982],[0.84,2.063,1.245],[-0.84,2.063,1.245]]);
  for (const s of [-1,1]) {
    p.box(glass,s*0.999,1.60,0.77,0.018,0.56,0.89);
    p.box(lower,s*1.003,0.735,0,0.026,0.125,4.8);
    p.box('#71787a',s*1.012,1.11,-0.28,0.023,0.055,0.22);
    p.box(lampWhite,s*0.71,0.91,2.752,0.32,0.12,0.08);
    p.box('#a43c37',s*0.85,1.115,-2.788,0.119,0.57,0.043);
    p.box('#cbd2d2',s*0.53,2.241,-0.84,0.069,0.028,2.87);
    p.oval(lower,s*1.095,1.51,1.34,0.125,0.11,0.145);
  }
  p.box('#5c6467',0,1.18,-2.805,0.014,1.56,0.018);
  p.box(lower,0,0.55,2.772,1.57,0.17,0.072);
}

function busShell(p, color) {
  p.shell('#e6e3d7', [
    [-5.92,1.18,0.36,2.86,3.02],[-5.70,1.27,0.29,2.92,3.09],
    [5.47,1.27,0.29,2.92,3.09],[5.92,1.18,0.35,2.69,2.87]
  ]);
  p.box(glass,0,1.97,5.914,2.22,1.19,0.042);
  p.box('#20292e',0,2.69,5.916,2.20,0.205,0.044);
  p.box('#f1c361',0,2.683,5.942,0.99,0.046,0.01);
  p.box(lower,0,1.94,5.946,0.038,1.16,0.016);
  p.box(glass,0,2.015,-5.92,2.10,0.93,0.034);
  for (const s of [-1,1]) {
    p.box(color,s*1.274,0.992,0,0.022,0.42,11.18);
    p.box('#dadecd',s*1.275,0.640,-0.2,0.023,0.073,10.64);
    for (let i=0;i<8;i++) {
      const z = -4.82+i*1.355;
      p.box(glass,s*1.273,2.04,z,0.018,1.02,1.27);
      p.box('#657783',s*1.286,2.22,z,0.011,0.025,1.24);
    }
    p.box(lampWhite,s*0.97,0.89,5.911,0.21,0.14,0.07);
    p.box('#aa3e33',s*1.05,1.05,-5.927,0.13,0.37,0.028);
  }
  for (const z of [3.63,-1.13]) {
    p.box(lower,-1.285,1.51,z,0.03,2.22,1.23);
    for (const offset of [-0.30,0.30]) p.box(glass,-1.307,1.63,z+offset,0.022,1.82,0.51);
  }
  p.box('#bec2b9',0,3.24,-1.40,1.5,0.29,3.20);
  for (let i=0;i<7;i++) p.box('#747f80',0,3.398,-2.6+i*0.34,1.04,0.024,0.068);
}

function centerBrakeLens(p,kind,lit) {
  const sedan = kind === 'car' || kind === 'ego';
  const y = sedan ? 1.28 : kind === 'van' ? 2.04 : 2.65;
  const rear = sedan ? -1.052 : kind === 'van' ? -2.813 : -5.938;
  const width = sedan ? .46 : .38;
  if(lit)p.box('#ff3330',0,y,rear-.013,width-.035,.052,.024);
  else p.box('#791e24',0,y,rear,width,.072,.024);
}

function lightParts(kind, side, turn) {
  const p = new Parts();
  const light = turn ? '#ffc14c' : '#ff3b32';
  if(!turn)centerBrakeLens(p,kind,true);
  if (kind === 'car' || kind === 'ego') {
    if (turn) {
      p.rod(light,[side*0.72,0.74,2.193],[side*0.83,0.785,2.047],0.036);
      p.rod(light,[side*0.858,0.852,-2.158],[side*0.90,0.866,-1.988],0.045);
    } else {
      for (const s of [-1,1]) {
        p.rod(light,[s*0.48,0.828,-2.327],[s*0.692,0.837,-2.286],0.05);
        p.rod(light,[s*0.692,0.837,-2.286],[s*0.855,0.85,-2.183],0.048);
      }
    }
  } else {
    const profile = profiles[kind];
    const nearEnd = profile.length / 2 + 0.026;
    const atX = profile.width * 0.412;
    if (turn) {
      for (const direction of [1,-1]) p.box(light,side*atX,0.92,direction*nearEnd,0.15,0.09,0.03);
    } else {
      for (const s of [-1,1]) p.box(light,s*atX,1.12,-nearEnd,0.13,0.29,0.03);
    }
  }
  return p.bake();
}

function legParts(color) {
  const p = new Parts();
  p.rod(color,[0,0,0],[0,-0.63,0.028],0.078);
  p.oval('#3e4141',0,-0.685,0.082,0.084,0.069,0.151);
  return p.bake();
}

function pedestrianBody(p, color) {
  p.oval(color,0,1.17,0,0.245,0.32,0.134);
  p.oval('#343c41',0,0.92,-0.004,0.19,0.15,0.13);
  p.oval(skin,0,1.58,0.02,0.122,0.159,0.119);
  p.oval('#514537',0,1.68,-0.01,0.124,0.087,0.121);
  for (const s of [-1,1]) {
    p.rod(color,[s*0.185,1.35,0],[s*0.25,1.08,-s*0.043],0.076);
    p.rod(skin,[s*0.25,1.08,-s*0.043],[s*0.26,0.87,s*0.055],0.045);
  }
}

function bicycleFrame(p) {
  for (const z of [-0.51,0.51]) {
    const c = [0,0.333,z];
    for (let i=0;i<22;i++) {
      const a = i*2*Math.PI/22;
      const b = (i+1)*2*Math.PI/22;
      const point = angle => [0,0.333+0.31*Math.sin(angle),z+0.31*Math.cos(angle)];
      p.rod(rubber,point(a),point(b),0.022);
      if (i%3===0) p.rod(alloy,c,point(a),0.005);
    }
  }
  const axle = [0,0.34,-0.51], rear = [0,0.75,-0.19], crank = [0,0.34,-0.02], handle = [0,0.79,0.36];
  for (const [a,b] of [[axle,rear],[rear,crank],[crank,axle],[crank,handle],[handle,rear],[handle,[0,0.33,0.51]]])
    p.rod('#ba6543',a,b,0.025);
  p.rod(lower,[-0.22,0.91,0.36],[0.22,0.91,0.36],0.023);
  p.oval(lower,0,0.81,-0.19,0.081,0.045,0.144);
}

function cyclistBody(p,color){
  bicycleFrame(p);
  p.rod(color,[0,0.91,-0.20],[0,1.27,0.02],0.155);
  p.oval(skin,0,1.44,0.115,0.10,0.122,0.109);
  p.oval('#e0dfcd',0,1.53,0.115,0.13,0.086,0.164);
  for (const s of [-1,1]) {
    const knee = [s*0.12,0.63+s*0.094,0.115];
    p.rod('#39444b',[s*0.095,0.89,-0.17],knee,0.075);
    p.rod(skin,knee,[s*0.12,0.35+s*0.12,-s*0.07],0.05);
    p.rod(color,[s*0.125,1.23,0.03],[s*0.18,1.08,0.14],0.065);
    p.rod(skin,[s*0.18,1.08,0.14],[s*0.19,0.93,0.37],0.044);
  }
}

function assets(kind, color) {
  const key = kind + '/' + new T.Color(color).getHexString();
  if (paintCache.has(key)) return paintCache.get(key);
  const p = new Parts();
  switch (kind) {
    case 'ego': case 'car': carShell(p,color,kind === 'ego'); break;
    case 'van': vanShell(p,color); break;
    case 'bus': busShell(p,color); break;
    case 'pedestrian': pedestrianBody(p,color); break;
    case 'bike': cyclistBody(p,color); break;
  }
  if(profiles[kind])centerBrakeLens(p,kind,false);
  if (profiles[kind] && kind !== 'ego') {
    const {width,radius,axles} = profiles[kind];
    for (const side of [-1,1])
      for (const z of axles) makeWheel(p,(width/2-0.055)*side,radius,z,radius,side,false);
  }
  const geometry = p.bake();
  paintCache.set(key,geometry);
  return geometry;
}

const lampCache = new Map();
function lamp(kind, type, side = 0) {
  const key = [kind,type,side].join('/');
  if (!lampCache.has(key)) lampCache.set(key,lightParts(kind,side,type === 'turn'));
  const item = mesh(lampCache.get(key), type === 'turn' ? turnLight : brakeLight);
  item.castShadow = false;
  item.receiveShadow = false;
  item.visible = false;
  return item;
}

let legGeometry,frameGeometry;
export function showFall(group,actor){
  const motion=group.userData.motion;
  if(!motion.fall){
    let frame=null;
    if(actor.injury.bicycle){
      if(!frameGeometry){const p=new Parts();bicycleFrame(p);frameGeometry=p.bake();}
      frame=mesh(frameGeometry);
    }
    motion.fall=createFallView(actor.color,frame);
    group.clear();group.add(motion.fall.group);
    group.position.set(0,0,0);group.rotation.set(0,0,0);
  }
  motion.fall.update(actor.injury);
}

export function createVehicle(kind = 'car', color = '#719299') {
  if (!['ego','car','van','bus','bike','pedestrian'].includes(kind)) throw new RangeError('Unknown actor type '+kind);
  if (kind === 'ego') color = '#ff703e';
  const group = new T.Group();
  group.name = kind;
  group.add(mesh(assets(kind,color)));
  const motion = { kind, wheels: [], legs: [], angle: 0, previousTime: null };
  group.userData.motion = motion;
  if (profiles[kind]) {
    motion.brakes = lamp(kind,'brake');
    motion.left = lamp(kind,'turn',1);
    motion.right = lamp(kind,'turn',-1);
    group.add(motion.brakes,motion.left,motion.right);
  }
  if (kind === 'ego') {
    const {width,radius,axles} = profiles.ego;
    for (const side of [-1,1]) {
      if (!wheelCache.has(side)) {
        const p = new Parts();
        makeWheel(p,0,0,0,radius,side,true);
        wheelCache.set(side,p.bake());
      }
      for (const z of axles) {
        const hub = new T.Group();
        const wheel = mesh(wheelCache.get(side));
        hub.add(wheel);
        hub.position.set(side*(width/2-0.055),radius,z);
        group.add(hub);
        motion.wheels.push({hub,wheel,front:z>0});
      }
    }
  }
  if (kind === 'pedestrian') {
    legGeometry ??= legParts('#34434b');
    for (const side of [-1,1]) {
      const leg = mesh(legGeometry);
      leg.position.set(0.09*side,0.755,0);
      group.add(leg);
      motion.legs.push(leg);
    }
  }
  return group;
}

export function animateVehicle(group, {speed = 0, roadWheel = 0, brake = 0, indicator = 'off', time = 0} = {}) {
  const m = group.userData.motion;
  if (!m) return;
  const dt = m.previousTime === null ? 0 : Math.max(0,Math.min(0.2,time - m.previousTime));
  m.previousTime = time;
  if (m.brakes) {
    m.brakes.visible = brake > 0.08;
    const lit = Math.floor(time / 0.37) % 2 === 0;
    m.left.visible = lit && (indicator === 'left' || indicator === 'hazard');
    m.right.visible = lit && (indicator === 'right' || indicator === 'hazard');
  }
  if (m.wheels.length) {
    m.angle = (m.angle + speed*dt/profiles.ego.radius) % (2*Math.PI);
    for (const {hub,wheel,front} of m.wheels) {
      wheel.rotation.x = m.angle;
      if (front) hub.rotation.y = -frontWheelAngle(roadWheel,hub.position.x);
    }
  }
  if (m.legs.length) {
    m.angle += Math.abs(speed)*dt*5.1;
    const stride = Math.min(1,Math.abs(speed))*0.43*Math.sin(m.angle);
    m.legs[0].rotation.x = stride;
    m.legs[1].rotation.x = -stride;
  }
}
