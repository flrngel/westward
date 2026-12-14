// Training-only fork of a recorded simulator state. Never imported by the policy.
export function recorder(sim){
 const fixed=new WeakSet(),todo=[sim.net,sim.walking,sim.data,sim.city,sim.route,sim.choices,sim.origin,sim.destination,sim.goal];
 const visit=(obj,put)=>{if(obj instanceof Map){for(const [k,v]of obj){put(k);put(v)}}else if(obj instanceof Set){for(const v of obj)put(v)}else if(!ArrayBuffer.isView(obj)){for(const k of Object.keys(obj))put(obj[k])}};
 while(todo.length){const x=todo.pop();if(!x||typeof x!=='object'||fixed.has(x))continue;fixed.add(x);visit(x,v=>todo.push(v))}
 const exempt=new Set(['net','walking','city','data','surfaces','route','choices','origin','destination','goal']);
 function copyTree(obj,seen=new Map()){
  if(obj===null||typeof obj!=='object'||fixed.has(obj))return obj;
  if(seen.has(obj))return seen.get(obj);
  if(obj instanceof WeakMap||obj instanceof WeakSet||obj instanceof Promise)throw Error('Unexpected mutable opaque state');
  if(ArrayBuffer.isView(obj))return obj.slice();
  const x=Array.isArray(obj)?[]:obj instanceof Set?new Set():obj instanceof Map?new Map():Object.create(Object.getPrototypeOf(obj));seen.set(obj,x);
  if(obj instanceof Map)for(const [k,v]of obj)x.set(copyTree(k,seen),copyTree(v,seen));
  else if(obj instanceof Set)for(const v of obj)x.add(copyTree(v,seen));
  else for(const k of Object.keys(obj))x[k]=copyTree(obj[k],seen);return x;
 }
 function marks(){return [...sim.activeMarks].map(m=>[m,m.occupied,m.waiting])}
 // The network is shared, but an off-route branch can replace route choices.
 // Preserve the bindings from this instant even when the simulator replans.
 function snap(){
  const dyn=Object.fromEntries(Object.entries(sim).filter(([k])=>!exempt.has(k)));
  return {dyn:copyTree(dyn),marks:marks(),refs:Object.fromEntries([...exempt].map(k=>[k,sim[k]])),
    remainingM:sim.remaining(),remainingSeconds:sim.remainingSeconds()};
 }
 function restore(s){for(const m of sim.activeMarks){m.occupied=0;m.waiting=0}for(const [m,a,b]of s.marks){m.occupied=a;m.waiting=b}
  const x=copyTree(s.dyn);for(const k of Object.keys(sim))if(!exempt.has(k)&&!(k in x))delete sim[k];Object.assign(sim,s.refs,x);
  if(sim.remaining()!==s.remainingM||sim.remainingSeconds()!==s.remainingSeconds)throw Error('Training fork changed route progress');
  // A cache for the road tile last examined by the previous branch is secondary.
  sim.surfaces.localKey=null;
 }
 return {snap,restore}
}
