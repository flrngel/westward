"""Replay clean instrument tapes with the original renderer cadence when needed."""

REPLAY = """items=>{for(const [fr,c,odo] of items){rec.takeTrainingInstruments();const {info:i}=rec.trialStep(c);
if(i.frame!==fr+12||Math.abs(i.odometerM-odo)>1e-6||i.collisions||i.contacts.contacts||i.disabled||
i.motion!=='road'||i.signalCrossings.some(x=>x.aspect==='red'))throw Error('Native prefix did not match the clean tape');}}"""

RENDERED_REPLAY = REPLAY.replace("[fr,c,odo]", "[fr,c,odo,photo]").replace(
    "rec.takeTrainingInstruments();",
    "if(photo){rec.observe();}else{rec.takeTrainingInstruments();}",
)
