// node scripts/nike-commute/record.mjs /absolute/path/drive.mp4
import {createServer} from 'vite';
import {chromium} from 'playwright-core';
import {spawn} from 'node:child_process';
import {createWriteStream,existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {once} from 'node:events';
import {parseArgs} from 'node:util';

const {values,positionals}=parseArgs({allowPositionals:true,options:{
  scripted:{type:'boolean'},'resume-from':{type:'string'},checkpoint:{type:'string'},seed:{type:'string'},'route-start-m':{type:'string'}
}});
const [arg]=positionals;
if(positionals.length!==1||values.scripted&&(values['resume-from']||values.checkpoint||values.seed||values['route-start-m']))
  throw Error('Usage: record.mjs OUTPUT.mp4 [--scripted | [--resume-from PREVIOUS.mp4] [--checkpoint MLX_DIRECTORY] [--seed UINT32] [--route-start-m METRES]]');
if(!arg||!arg.endsWith('.mp4'))throw Error('Provide the output .mp4 path.');
const output=resolve(arg),log=output.slice(0,-4)+'.jsonl';
if(existsSync(output)||existsSync(log))throw Error('Choose a new output filename.');
const server=await createServer({logLevel:'error',server:{host:'127.0.0.1',port:0}});
let browser,encoder,journal;
try{
  await server.listen();
  if(!values.scripted){
    const script=fileURLToPath(new URL('./record-session.py',import.meta.url));
    const policy=spawn('python3',[script,output,'--url',server.resolvedUrls.local[0],...(values['resume-from']?['--resume-from',resolve(values['resume-from'])]:[]),
      ...(values['route-start-m']!==undefined?['--route-start-m',values['route-start-m']]:[]),
      ...(values.seed!==undefined?['--seed',values.seed]:[]),...(values.checkpoint?['--checkpoint',resolve(values.checkpoint)]:[])],{
      stdio:'inherit',env:{...process.env,PYTHONDONTWRITEBYTECODE:'1'}
    });
    try{
      const [code]=await once(policy,'close');
      if(code!==0)throw Error('Model recorder failed with exit code '+code);
    }finally{
      if(policy.exitCode===null)policy.kill();
    }
  }else{
    browser=await chromium.launch({channel:'chrome',args:['--use-angle=metal','--disable-background-timer-throttling']});
    const page=await browser.newPage({viewport:{width:1600,height:900}});
    page.on('pageerror',err=>console.error(err));
    await page.route('**/windshield-film',route=>route.fulfill({contentType:'text/html',body:'<canvas width="1600" height="900"></canvas>'}));
    await page.goto(server.resolvedUrls.local[0]+'windshield-film');
    await page.evaluate(async()=>{window.rec=await (await import('/scripts/nike-commute/film.js')).run();});
    encoder=spawn('ffmpeg',['-hide_banner','-loglevel','error','-f','image2pipe','-framerate','24','-c:v','mjpeg','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',output],{stdio:['pipe','ignore','inherit']});
    const encoded=once(encoder,'close');
    journal=createWriteStream(log,{flags:'wx'});
    for(let frame=0;;frame++){
      const {jpeg,info}=await page.evaluate(first=>first?window.rec.snapshot():window.rec.advance(),frame===0);
      const bytes=Buffer.from(jpeg,'base64');
      if(!encoder.stdin.write(bytes))await once(encoder.stdin,'drain');
      journal.write(JSON.stringify(info)+'\n');
      if(frame%300===0||info.arrived)console.log(frame,JSON.stringify(info));
      if(info.arrived){
        for(let hold=0;hold<48;hold++)if(!encoder.stdin.write(bytes))await once(encoder.stdin,'drain');
        break;
      }
      if(info.simSeconds>4200)throw Error('Arrival timeout');
    }
    encoder.stdin.end();
    const [code]=await encoded;
    if(code!==0)throw Error('Video encoding failed with '+code);
  }
}finally{
  journal?.end();encoder?.kill();await browser?.close();await server.close();
}
