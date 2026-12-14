// Training-only beam ranking. All candidates advance the original physical simulator.
import {trial} from './teacher_control.mjs';

export function rankWithContinuation(pool, sim, road, snapshots, mods, safe, currentHash, nearTurn) {
  if (!pool.length || pool.some(q => q.arrived)) return;
  // Keep inexpensive longitudinally diverse prefixes from every occupied lane.
  // Each gets its own traffic snapshot. No future from another branch is reused.
  const selected=[];
  for (const side of [-1,0,1]) {
    const candidates=pool.filter(q=>q.side===side).sort((a,b)=>b.score-a.score);
    for(const sep of [8,2]) for(const q of candidates) {
      if(selected.filter(a=>a.side===side).length>=3)break;
      if(!selected.some(a=>a.hash===q.hash || a.side===side && Math.abs(a.s-q.s)<sep &&
                            Math.abs(a.speed-q.speed)<1.2)) selected.push(q);
    }
  }
  const horizon=nearTurn?8:18;
  const optimistic=q=>q.score;
  for(const q of pool)q.lookaheadScore=-Infinity;
  for (const q of selected) {
    let best=-Infinity;
    const sides=[q.side];
    if(q.side) sides.push(0);
    for(const side of sides) {
      snapshots.restore(q.snap);
      if(currentHash()!==q.hash) throw Error('Mismatched teacher lookahead origin');
      const future=trial(sim,road,q.s,side,mods,horizon,0,nearTurn);
      if(!safe(future)||(!sim.arrived&&future.frames!==60*horizon))continue;
      const travel=future.progress;
      best=Math.max(best,q.s+travel+1.25*future.endSpeed);
    }
    q.lookaheadScore=best;
  }
  if(!selected.some(q=>Number.isFinite(q.lookaheadScore)))return;
  // Do not delete the original incumbent; a failed preview may still have a
  // later feasible change of lane. Only verified continuations receive credit.
  for(const q of pool)q.score=Number.isFinite(q.lookaheadScore)
    ?q.lookaheadScore+.05*(optimistic(q)-q.s):optimistic(q);
}
