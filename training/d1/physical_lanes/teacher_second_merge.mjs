// Rank instructor prefixes by two physical decisions with a newly observed gap between them.
// The runtime driver does not import the teaching search.
import {trial} from './teacher_control.mjs';
export function rankSecondMerge(pool,sim,road,op,mod,safe,fp,nearTurn){
  if(pool.length<2||pool.some(q=>q.arrived))return;
  const early=nearTurn?6:12,later=nearTurn?12:30,chosen=[];
  for(const lane of [-1,0,1]){
    const group=pool.filter(q=>q.side===lane).sort((a,b)=>b.score-a.score);
    if(!group.length)continue;
    chosen.push(group[0]);
    const other=group.find(q=>Math.abs(q.s-group[0].s)>5||Math.abs(q.speed-group[0].speed)>2);
    if(other)chosen.push(other);
  }
  const legal=(s,lane,v)=>[0,...[-1,1].filter(side=>side===lane||road.span(s,side)[1]-s>Math.max(70.,v*9.))];
  const ok=(r,n)=>safe(r)&&(sim.arrived||r.frames===60*n);
  const restore=(snap,hash)=>{op.restore(snap);if(fp()!==hash)throw Error('Changed instructor continuation');};
  const objective=(s,v,t,arrived)=>s+.9*v+(arrived?7*Math.max(0,early+later-t):0);
  let wins=0;
  for(const q of chosen){
    const choices=[];
    for(const side of legal(q.s,q.side,q.speed)){
      restore(q.snap,q.hash);
      const z=trial(sim,road,q.s,side,mod,early,0,true);
      if(!ok(z,early))continue;
      const s=q.s+z.progress,pose=road.project(sim.ego.x,sim.ego.z,road.index(s),-8,12);
      choices.push({s,v:sim.ego.speed,elapsed:z.frames/60,arrived:sim.arrived,side:Math.abs(pose.side)>1.6?Math.sign(pose.side):0,snap:op.snap(),hash:fp()});
    }
    let best=-Infinity;
    for(const a of choices){
      if(a.arrived){best=Math.max(best,objective(a.s,a.v,a.elapsed,true));continue;}
      for(const side of legal(a.s,a.side,a.v)){
        restore(a.snap,a.hash);const w=trial(sim,road,a.s,side,mod,later,0,true);
        if(ok(w,later))best=Math.max(best,objective(a.s+w.progress,w.endSpeed,a.elapsed+w.frames/60,sim.arrived));
      }
    }
    if(Number.isFinite(best)){q.continuationScore=best;wins++;}
  }
  if(wins)for(const q of pool)if(Number.isFinite(q.continuationScore))q.score=q.continuationScore;
}
