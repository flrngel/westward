import {CAMERAS} from './rig.js';
import {locations} from './road-utils.js';
import {scenario} from './experiment.js';
import {densityOptions,trafficPresets} from './traffic-presets.js';

const $=id=>document.getElementById(id);
export function showExperiment({show,select,config,start,locked,release}){
  if(locked){
    show('Experiment control','<p>A trainer owns the simulation clock. Each action advances an exact number of ticks.</p><button id="release-clock" class="primary">Return to manual driving</button>','experiment');
    $('release-clock').onclick=release;return;
  }
  const preset=trafficPresets[config.density];
  const places=locations.map(l=>[l.id,l.label]);
  const field=(label,key,pairs)=>select(label,'exp-'+key,pairs,String(config[key]));
  const num=(label,key,min,max)=>'<label>'+label+'<input type="number" required id="exp-'+key+'" value="'+config[key]+'" min="'+min+'" max="'+max+'" step="1"></label>';
  const checks=CAMERAS.map(c=>'<label><input type="checkbox" value="'+c.id+'" '+(config.cameras.includes(c.id)?'checked':'')+'>'+c.label+'</label>').join('');
  show('Experiment control','<form id="exp-form"><fieldset><legend>Scenario</legend><div class="exp-grid">'+
    field('Origin','origin',places)+field('Destination','destination',places)+
    field('Route','routeIndex',[['0','Recommended'],['1','Alternative 1'],['2','Alternative 2']])+num('Traffic seed','seed',0,4294967295)+
    field('Traffic','density',densityOptions)+
    field('Weather','weather',[['clear','Clear'],['rain','Rain'],['dusk','Dusk']])+num('Episode limit (60 ticks/s)','maxTicks',1,216000)+
    field('Graphics','quality',[['atlas','Atlas'],['studio','Studio']])+num('Signal clock offset (seconds)','signalOffset',0,3600)+'</div></fieldset>'+
    '<details class="exp-pop"><summary>Custom traffic population</summary><label><input id="exp-custom" type="checkbox" '+(config.population?'checked':'')+'>Override preset targets</label><div class="exp-grid">'+
    [['vehicles','Motor vehicles',180,preset.motors],['pedestrians','Pedestrians',60,preset.peds],['bicycles','Bicycles',24,preset.bikes]].map(([key,label,max,initial])=>
      '<label>'+label+'<input id="pop-'+key+'" type="number" min="0" max="'+max+'" value="'+(config.population?.[key]??initial)+'"></label>').join('')+'</div></details>'+
    '<fieldset><legend>Policy cameras</legend><div class="exp-cameras">'+checks+'</div>'+
    field('Image size','width',[['160','160 × 90'],['320','320 × 180'],['640','640 × 360']])+'</fieldset>'+
    '<p id="exp-error" role="alert"></p><div class="exp-files"><button type="button" id="exp-import">Load JSON</button><button type="button" id="exp-save">Save JSON</button><input hidden type="file" id="exp-file" accept=".json,application/json"></div>'+
    '<button class="primary" type="submit">Start new drive</button></form>','experiment');
  function read(){
    const values={};
    for(const key of Object.keys(config)){
      if(key==='population'){
        values.population=$('exp-custom').checked?Object.fromEntries(['vehicles','pedestrians','bicycles'].map(k=>[k,$('pop-'+k).valueAsNumber])):null;
      }else if(key==='cameras')values.cameras=[...document.querySelectorAll('.exp-cameras input:checked')].map(n=>n.value);
      else values[key]=typeof config[key]==='number'?$('exp-'+key).valueAsNumber??Number($('exp-'+key).value):$('exp-'+key).value;
    }
    return scenario(values);
  }
  function run(fn){try{fn();}catch(error){$('exp-error').textContent=error.message;}}
  $('exp-form').onsubmit=e=>{e.preventDefault();run(()=>start(read()));};
  $('exp-save').onclick=()=>run(()=>{
    const c=read(),url=URL.createObjectURL(new Blob([JSON.stringify(c,null,2)],{type:'application/json'}));
    const a=document.createElement('a');a.href=url;a.download='westward-scenario-'+c.seed+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  $('exp-import').onclick=()=>$('exp-file').click();
  $('exp-file').onchange=async e=>{
    const file=e.target.files[0];if(!file)return;
    try{
      if(file.size>8192)throw Error('Scenario file exceeds 8 KiB.');
      const c=scenario(JSON.parse(await file.text()));
      for(const [key,value] of Object.entries(c)){
        if(key==='population'){
          $('exp-custom').checked=Boolean(value);
          if(value)for(const [k,v] of Object.entries(value))$('pop-'+k).value=v;
        }else if(key==='cameras'){for(const n of document.querySelectorAll('.exp-cameras input'))n.checked=value.includes(n.value);}
        else $('exp-'+key).value=value;
      }
      $('exp-error').textContent='';
    }catch(error){$('exp-error').textContent=error.message;}
  };
}
