import {shortStreet,streetName} from './navigation.js';

// A report keeps mapped names, route shields and unnamed ramps in travel order.
// Endpoints can lie inside a way, so bill only the traversed part of each edge.
export function routeRoadLegs(choice){
  const legs=[];
  for(const [i,edge] of choice.edges.entries()){
    const from=i===0?choice.startT:0,to=i===choice.edges.length-1?choice.endT:1;
    const meters=edge.length*Math.max(0,to-from);
    if(meters===0)continue;
    const name=shortStreet(streetName(edge)),ref=edge.road.ref||'',kind=edge.road.kind;
    let leg=legs.at(-1);
    if(!leg||leg.name!==name||leg.ref!==ref){
      leg={name,ref,kind,meters:0,wayIds:[]};legs.push(leg);
    }
    leg.meters+=meters;
    if(leg.wayIds.at(-1)!==edge.road.wayId)leg.wayIds.push(edge.road.wayId);
  }
  return legs;
}
