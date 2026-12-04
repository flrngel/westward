// Offline evaluator. Replay each prefix in the same seeded traffic, then replace
// exactly one 200 ms command and replay the same continuation for both actions.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {Network} from '../../src/network.js';
import {WalkingNetwork} from '../../src/walking.js';
import {Simulation} from '../../src/simulation.js';
import {terrainElevation} from '../../src/terrain-profile.js';
import {createRoadHeights} from '../../src/city-roads.js';
import {actorClearance} from '../../src/vehicle-contact.js';
import {routeSignalCrossings} from '../../scripts/nike-commute/operator-reference.js';

const input = JSON.parse(readFileSync(0, 'utf8'));
const load = name => JSON.parse(gunzipSync(readFileSync(new URL('../../public/data/'+name+'.json.gz',import.meta.url))));
const data = load('portland'), net = new Network(data);
const walking = new WalkingNetwork(data,load('crossings'),net);
data.markedCrossings = walking.markings;
data.walkableSegments = walking.pavement;
const elevation = terrainElevation(data.terrain);
const city = {elevation, roadElevation:createRoadHeights(data.roads,elevation)};
const sim = new Simulation(data,city,net,walking,{ephemeral:true});
const trip = {choices:sim.choices, goal:sim.goal, index:2};

function replay(index, action) {
  sim.density = 'moderate';
  sim.reset('burnside','nike',8421,trip);
  sim.lockstep = true;
  sim.setMode('agent');
  const signal = routeSignalCrossings(sim), crossings = [];
  let clearance = 1000, onRoad = true, startRemaining;
  for (let i=0; i<index+15; i++) {
    if (i===index) startRemaining = sim.remaining();
    sim.command(i===index ? action : input.rows[i].command);
    for (let j=0; j<12; j++) {
      sim.step(1/60);
      signal(crossings);
      if (i<index) continue;
      const e = sim.ego;
      onRoad &&= e.motion==='road';
      for (const a of sim.actors) {
        if (Math.abs(e.y-a.y)>2.7) continue;
        const distance = Math.hypot(a.x-e.x,a.z-e.z);
        if (distance>20) continue;
        clearance = Math.min(clearance,actorClearance(e,a));
      }
    }
    if (i<index) {
      assert.ok(Math.abs(sim.ego.odometer-input.rows[i].odometer)<.002,'Replay diverged at decision '+i);
    }
    if (i===index-1) crossings.length=0;
  }
  const unsafe = !onRoad || sim.disabled || sim.ego.collisions>0 || sim.safety.current.counts.contacts>0 ||
                 crossings.some(e=>e.aspect==='red');
  return {unsafe, progressM:startRemaining-sim.remaining(), clearanceM:clearance,
          odometer:sim.ego.odometer, speedMps:sim.ego.speed, collisions:sim.ego.collisions,
          red:crossings.filter(e=>e.aspect==='red').length};
}

const output = {}, records = [];
for (const {index,teacher,candidates,regulated} of input.cases) {
  const trials = {};
  for (const [name,command] of Object.entries(candidates)) trials[name]=replay(index,command);
  const end = input.rows[index+14], observed = trials[teacher];
  assert.ok(Math.abs(observed.odometer-end.odometer)<.002 && Math.abs(observed.speedMps-end.speedMps)<.002,
            'Original branch failed endpoint parity at '+index);
  records.push({frame:index*12, teacher, trials});
  const viable = Object.entries(trials).filter(([,t])=>!t.unsafe && t.clearanceM>1.5)
    .sort((a,b)=>b[1].progressM-a[1].progressM);
  if (!viable.length) continue;
  const [action,best] = viable[0];
  // Near traffic controls, demand the recorded teacher or an actual safety violation.
  if (regulated && action!==teacher && !observed.unsafe) continue;
  const runner = Object.entries(trials).filter(([name,t])=>name!==action&&!t.unsafe);
  if (runner.some(([,t])=>best.progressM-t.progressM<.55)) continue;
  output[index*12]={kind:'physics_branch',action,teacher,horizonSeconds:3,interventionSeconds:.2,trials};
}
console.log(JSON.stringify({evaluated:input.cases.length, labels:output,records}));
