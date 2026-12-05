// Replay with the same Chrome engine and tile geometry as the camera recorder.
import {createReadStream} from 'node:fs';
import {once} from 'node:events';
import readline from 'node:readline';
import {chromium} from 'playwright-core';
import {createServer} from 'vite';
import {verifyTraffic} from './verify-traffic.js';

const [log]=process.argv.slice(2);
if(!log)throw Error('Pass a continuous model recording');
const server=await createServer({logLevel:'error',server:{host:'127.0.0.1',port:0,hmr:false}});
let browser;
try{
  await server.listen();
  browser=await chromium.launch({channel:'chrome',args:['--use-angle=metal']});
  const page=await browser.newPage({viewport:{width:1600,height:900}});
  await page.route('**/traffic-replay',r=>r.fulfill({contentType:'text/html',body:'<canvas></canvas>'}));
  await page.goto(server.resolvedUrls.local[0]+'traffic-replay');
  let ready=false;
  const batch=[],references=[];
  async function flush(){
    if(!batch.length)return;
    const targets=await page.evaluate(rows=>window.rec.replay(rows,true),batch);
    for(const [i,target] of targets.entries()){
      if(references[i])verifyTraffic(references[i],target);
      if(!process.stdout.write(JSON.stringify(target)+'\n'))await once(process.stdout,'drain');
    }
    batch.length=references.length=0;
  }
  for await(const line of readline.createInterface({input:createReadStream(log)})){
    const r=JSON.parse(line),op=r.operator;
    if(!ready){
      await page.evaluate(async options=>{
        const {run}=await import('/scripts/nike-commute/film.js');
        window.rec=await run({modelDrive:true,...options});
      },{seed:op.trafficSeed??8421,routeStartM:op.routeStartM??0,trafficDensity:op.trafficDensity??'city'});
      ready=true;
    }
    batch.push({start:r.observationFrame,end:op.frame,episodeId:op.episodeId,command:r.command,
      odometerM:op.odometerM,speedMph:op.speedMph,collisions:op.collisions,peopleHit:op.contacts.peopleHit});
    const ref=r.operatorReference;
    references.push(ref?{frame:ref.frame,actors:ref.actors,signals:ref.signals}:null);
    if(batch.length===32)await flush();
  }
  await flush();
}finally{
  await browser?.close();
  await server.close();
}
