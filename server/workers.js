// Each worker has its own simulator process, operator token, storage and WebGL
// renderer. A single Chromium process can host several isolated contexts.
import {spawn} from 'node:child_process';
import {randomBytes} from 'node:crypto';
import {access,link,mkdtemp,unlink,writeFile,rmdir} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import {once} from 'node:events';
import {chromium} from 'playwright-core';

const {values}=parseArgs({options:{count:{type:'string',default:'1'},'base-port':{type:'string',default:'4310'},manifest:{type:'string'}}});
const count=Number(values.count),base=Number(values['base-port']);
if(!Number.isInteger(count)||count<1||count>8||!Number.isInteger(base)||base<1024||base+count*2-1>65535)
  throw Error('Use 1–8 workers and a valid unprivileged base port.');
const root=fileURLToPath(new URL('../',import.meta.url));
await access(path.join(root,'dist/index.html'));
const temporary=await mkdtemp(path.join(tmpdir(),'westward-workers-'));
const manifest=path.resolve(values.manifest??path.join(temporary,'workers.json'));
const children=[],secrets=()=>randomBytes(24).toString('hex');
let browser,created=false,closing=false,exitSignal;
const shutdown=new Promise(resolve=>{exitSignal=resolve;});
function stop(reason){
  if(!closing){closing=true;exitSignal(reason);}
}
process.once('SIGINT',()=>stop());process.once('SIGTERM',()=>stop());
let staged;
try{
  const flags=['--disable-background-timer-throttling','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows'];
  if(process.platform==='darwin')flags.push('--use-angle=metal');
  const options={headless:true,args:flags};
  if(process.env.WESTWARD_CHROME_PATH)browser=await chromium.launch({...options,executablePath:process.env.WESTWARD_CHROME_PATH});
  else{
    try{browser=await chromium.launch({...options,channel:'chrome'});}
    catch{browser=await chromium.launch(options);}
  }
  browser.on('disconnected',()=>stop('Chromium disconnected'));
  const workers=[];
  for(let i=0;i<count&&!closing;i++){
    const port=base+i*2,token=secrets(),url='http://127.0.0.1:'+port;
    const child=spawn(process.execPath,['server/start.js'],{cwd:root,env:{...process.env,OPERATOR_PORT:String(port),
      AGENT_PORT:String(port+1),AGENT_HOST:'127.0.0.1',WESTWARD_OPERATOR_TOKEN:token,WESTWARD_AGENT_TOKEN:secrets()},stdio:['ignore','pipe','inherit']});
    children.push(child);child.once('exit',()=>stop('Simulator listener exited on port '+port));
    await Promise.race([once(child.stdout,'data'),once(child,'exit').then(()=>{throw Error('Could not start listener on port '+port);})]);
    const context=await browser.newContext({viewport:{width:640,height:360},deviceScaleFactor:1});
    const login=await context.request.get(url+'/launch?key='+token);
    if(!login.ok())throw Error('Worker authentication failed');
    const page=await context.newPage();page.on('crash',()=>stop('Worker renderer crashed'));
    await page.goto(url+'/?worker=1');
    await page.locator('#loading').waitFor({state:'hidden',timeout:120000});
    await page.waitForFunction(async()=>(await (await fetch('/operator/ready')).json()).ready,null,{timeout:15000});
    workers.push({url,token});
    console.log('Worker '+(i+1)+' ready on port '+port);
  }
  if(!closing){
    // Publish only a complete manifest. An existing manifest belongs to its owner.
    staged=manifest+'.'+secrets()+'.tmp';
    await writeFile(staged,JSON.stringify({version:1,workers},null,2)+'\n',{mode:0o600,flag:'wx'});
    await link(staged,manifest);created=true;
    await unlink(staged);staged=null;
    console.log('Trainer manifest: '+manifest);
  }
  const reason=await shutdown;if(reason)throw Error(reason);
}catch(error){console.error('Worker launcher: '+error.message.replace(/key=[a-z0-9]+/gi,'key=…'));process.exitCode=1;}
finally{
  closing=true;
  for(const child of children)if(child.exitCode===null)child.kill();
  await browser?.close();
  if(staged)await unlink(staged).catch(()=>{});
  if(created)await unlink(manifest).catch(()=>{});
  await rmdir(temporary).catch(()=>{});
}
