// Run against a disposable local launcher manifest; this resets its first worker.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash,randomUUID} from 'node:crypto';

const manifest=process.argv[2];
if(!manifest)throw Error('Pass the path to a disposable worker manifest');
const {workers:[worker]}=JSON.parse(await readFile(manifest,'utf8'));
async function send(endpoint,body,expected=200){
  const r=await fetch(worker.url+'/operator/experiment/'+endpoint,{method:'POST',
    headers:{Authorization:'Bearer '+worker.token,'Content-Type':'application/json'},body:JSON.stringify(body)});
  const data=await r.json();
  assert.equal(r.status,expected,data.error);return data;
}
const config={seed:92,origin:'burnside',destination:'nike',weather:'clear',density:'quiet',quality:'atlas',
  width:160,cameras:['front-main','rear'],maxTicks:73};
const action={steer:0,throttle:.4,brake:0};
const reset=(changes={})=>send('reset',{...config,...changes,requestId:randomUUID()});
function stamp(r){
  return {frame:r.frame,reward:r.reward,info:r.info,images:Object.values(r.cameras).map(uri=>{
    assert.match(uri,/^data:image\/jpeg;base64,/);const b=Buffer.from(uri.split(',')[1],'base64');
    assert.equal(b.readUInt16BE(0),0xffd8);return createHash('sha256').update(b).digest('hex');
  })};
}
const first=await reset();assert.equal(first.frame,0);assert.deepEqual(Object.keys(first.cameras),config.cameras);
assert.notEqual(stamp(first).images[0],stamp(first).images[1]);
const request={episodeId:first.episodeId,expectedFrame:0,ticks:60,action,requestId:randomUUID()};
const start=performance.now(),step=await send('step',request),wall=(performance.now()-start)/1000;
assert.equal(step.frame,60);assert.equal(step.info.ticks,60);
assert.equal(step.terminated,false);assert.equal(step.truncated,false);
assert.deepEqual(await send('step',request),step);
await send('step',{...request,ticks:8},409);
await send('step',{...request,requestId:randomUUID()},409);
const terminal=await send('step',{...request,expectedFrame:60,requestId:randomUUID()});
assert.equal(terminal.frame,73);assert.equal(terminal.truncated,true);assert.equal(terminal.info.ticks,13);
await send('step',{...request,expectedFrame:73,requestId:randomUUID()},409);
const repeat=await reset();assert.notEqual(repeat.episodeId,first.episodeId);
assert.deepEqual(stamp(repeat),stamp(first),'Reset replay changed');
const replay=await send('step',{...request,episodeId:repeat.episodeId,requestId:randomUUID()});
assert.deepEqual(stamp(replay),stamp(step),'Action replay changed');
const alternate=await reset({seed:93});assert.notDeepEqual(stamp(alternate).images,stamp(first).images,'Traffic seed had no visible effect');
console.log(JSON.stringify({replay:'identical images, rewards and metrics',acceptedFrame:60,truncatedFrame:73,
  speedIncludingTwoCameras:+(1/wall).toFixed(2),odometerM:+step.info.odometerM.toFixed(3)}));
