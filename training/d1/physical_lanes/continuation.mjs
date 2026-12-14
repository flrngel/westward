// A short native-menu command followed by the same responding traffic controller in both arms.
import {decisionTrial} from './decision_trial.mjs';
import {trial} from './reference_follower.mjs';
export function continuation(s,rr,j,go,modules){
 const prefix=decisionTrial(s,rr,{...j,holdTicks:4,terminalTicks:0},go,modules);
 const pos=rr.project(s.ego.x,s.ego.z,rr.index(j.station),-12,40);
 const onward=prefix.frames===48&&!prefix.disabled&&!prefix.collisions
  ? trial(s,rr,pos.s,0,modules,24) : null;
 const end=rr.project(s.ego.x,s.ego.z,rr.index(pos.s),-15,315);
 return {prefix,onward,station:end.s};
}
