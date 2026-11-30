// Test-only scene loaded by check-camera-crossing.py into an isolated browser page.
import {loadMap} from '../src/load-map.js';
import {Graphics} from '../src/graphics.js';
import {Simulation} from '../src/simulation.js';
import {Experiment} from '../src/experiment.js';

export async function startCrossing(canvas, scenario){
  const {data,net,walking}=await loadMap();
  const graphics=new Graphics(canvas,data,'studio');
  const sim=new Simulation(data,graphics.city,net,walking,{ephemeral:true});
  const experiment=new Experiment(sim,graphics,()=>{});
  // Install the encounter during reset, before the first camera exposure.
  const reset=sim.reset.bind(sim);
  sim.reset=(...args)=>{
    reset(...args);
    const ego=sim.ego,ux=Math.sin(ego.yaw),uz=Math.cos(ego.yaw);
    ego.speed=5;
    const origin={x:ego.x+15*ux,z:ego.z+15*uz};
    const person={id:'npc-1',kind:'pedestrian',color:'#306765',yaw:ego.yaw-Math.PI/2,
      speed:1,desired:1,waiting:false,brake:0,indicator:'off'};
    function place(t){
      const walked=Math.min(t,1.65)+Math.max(0,t-6);
      const left=Math.min(6,-1.65+walked);
      person.x=origin.x+uz*left;person.z=origin.z-ux*left;
      person.y=sim.city.roadElevation(ego.edge.road,person.x,person.z);
      person.speed=(t<1.65||t>=6)&&left<6?1:0;
    }
    place(0);sim.actors=[person];
    sim.trafficUpdate=()=>{};
    const ordinary=sim.advanceActor.bind(sim);
    sim.advanceActor=(actor,dt)=>actor.injury?ordinary(actor,dt):place(sim.elapsed);
  };
  const first=await experiment.handle('reset',{...scenario,requestId:crypto.randomUUID()});
  return {first,step:request=>experiment.handle('step',{...request,requestId:crypto.randomUUID()})};
}
