// Operator ground truth. Camera observations carry only an episode/frame key.
export class SafetyLog{
  constructor(ephemeral=false){
    this.ephemeral=ephemeral;
    this.runs=new Map();
    this.storage=ephemeral||typeof indexedDB==='undefined'?null:new Promise(resolve=>{
      const open=indexedDB.open('westward-safety',1);
      open.onupgradeneeded=()=>{
        open.result.createObjectStore('episodes',{keyPath:'episodeId'});
        open.result.createObjectStore('events',{keyPath:['episodeId','id']});
      };
      open.onerror=()=>resolve(null);open.onsuccess=()=>resolve(open.result);
    });
  }
  async save(meta,event){
    const db=await this.storage;if(!db)return;
    const tx=db.transaction(event?['episodes','events']:['episodes'],'readwrite');
    tx.objectStore('episodes').put(meta);if(event)tx.objectStore('events').put(event);
  }
  begin(sim){
    if(this.current)this.checkpoint(sim.frame,sim.elapsed);
    const episodeId=crypto.randomUUID?.()??Array.from(crypto.getRandomValues(new Uint8Array(16)),v=>v.toString(16).padStart(2,'0')).join('');
    this.current={episodeId,origin:sim.origin.id,destination:sim.destination.id,startedAt:new Date().toISOString(),
      frame:0,time:0,counts:{contacts:0,peopleHit:0,knockdowns:0,fatalities:0},events:[]};
    if(this.ephemeral)this.runs.clear();
    this.runs.set(episodeId,this.current);this.people=new Set();this.lastEgoEvent=null;
    this.checkpoint(0,0);
  }
  checkpoint(frame,time,event){
    Object.assign(this.current,{frame,time});
    const {events,...meta}=this.current;
    this.save({...meta,counts:{...meta.counts},lastId:events.length},event).catch(()=>{});
  }
  record(sim,source,person,contact){
    const run=this.current,counts=run.counts;
    const event={episodeId:run.episodeId,id:run.events.length+1,frame:sim.frame,time:sim.elapsed,
      type:'vehicle_pedestrian_contact',vehicleId:source.id||'ego',pedestrianId:person.id,...contact};
    run.events.push(event);
    if(source===sim.ego){
      this.lastEgoEvent=event;counts.contacts++;this.people.add(person.id);counts.peopleHit=this.people.size;
      if(contact.newKnockdown)counts.knockdowns++;if(contact.newFatality)counts.fatalities++;
    }
    this.checkpoint(sim.frame,sim.elapsed,event);
  }
  async stored(table,key,all=false){
    const db=await this.storage;if(!db)return all?[]:undefined;
    return new Promise((resolve,reject)=>{
      const store=db.transaction(table).objectStore(table),request=all?store.getAll(key):store.get(key);
      request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error);
    });
  }
  async report(episodeId,after=0,limit=250){
    const run=this.runs.get(episodeId);
    let metadata,items;
    if(run){
      const {events,...rest}=run;metadata={...rest,counts:{...rest.counts},lastId:events.length};items=events.slice(after,after+limit);
    }else{
      metadata=await this.stored('episodes',episodeId);
      if(!metadata)throw Error('Unknown training episode');
      items=await this.stored('events',IDBKeyRange.bound([episodeId,after+1],[episodeId,after+limit]),true);
    }
    return {...metadata,events:items,nextAfter:items.at(-1)?.id??after};
  }
  async export(){
    const saved=await this.stored('episodes',undefined,true).catch(()=>[]);
    const events=await this.stored('events',undefined,true).catch(()=>[]);
    const episodes=new Map(saved.map(row=>[row.episodeId,row]));
    for(const [id,{events,...meta}] of this.runs)episodes.set(id,{...meta,lastId:events.length});
    return {schemaVersion:1,episodes:[...episodes.values()],events:[
      ...events.filter(e=>!this.runs.has(e.episodeId)),...[...this.runs.values()].flatMap(r=>r.events)]};
  }
}
