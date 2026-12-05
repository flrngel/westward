export function verifyTraffic(ref,pending){
    const actors=new Map(pending.actors.map(a=>[a.actorId,a]));
    const actorMatches=a=>{
      const b=actors.get(a.actorId);
      return b&&a.kind===b.kind&&Math.hypot(...a.center.map((n,i)=>n-b.center[i]))<.001&&Math.abs(a.axisDeg-b.axisDeg)<.01;
    };
    const signalMatches=(a,i)=>{
      const b=pending.signals[i];
      return a.aspect===b.aspect&&a.onRoute===b.onRoute&&Math.hypot(...a.center.map((n,j)=>n-b.center[j]))<.001;
    };
    if(ref.frame!==pending.frame||actors.size!==ref.actors.length||!ref.actors.every(actorMatches)||
      pending.signals.length!==ref.signals.length||!ref.signals.every(signalMatches))
      throw Error('Traffic replay disagrees with the recorded exposure at '+pending.frame);
}
