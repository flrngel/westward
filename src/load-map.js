import {Network} from './network.js';
import {WalkingNetwork} from './walking.js';

async function readMap(name){
  const response=await fetch('/data/'+name+'.json.gz');
  if(!response.ok)throw Error('Map download failed ('+response.status+')');
  const raw=new Uint8Array(await response.arrayBuffer());
  if(raw[0]===31&&raw[1]===139)
    return new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).json();
  return JSON.parse(new TextDecoder().decode(raw));
}

export async function loadMap(){
  const [data,footways]=await Promise.all([readMap('portland'),readMap('crossings')]);
  const net=new Network(data),walking=new WalkingNetwork(data,footways,net);
  data.markedCrossings=walking.markings;data.walkableSegments=walking.pavement;
  return {data,net,walking};
}
