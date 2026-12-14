export const DEFAULT_DENSITY='moderate';
export const trafficPresets={
  empty:{label:'Empty roads',motors:0,near:0,peds:0,bikes:0,headway:1.55},
  quiet:{label:'Light traffic',motors:38,near:5,peds:7,bikes:3,headway:1.85},
  moderate:{label:'Moderate city traffic',motors:72,near:10,peds:19,bikes:7,headway:1.45},
  city:{label:'Busy city traffic',motors:106,near:15,peds:19,bikes:7,headway:1.45},
  rush:{label:'Rush hour',motors:164,near:23,peds:28,bikes:10,headway:1.3},
};
export const densityOptions=Object.entries(trafficPresets).map(([id,preset])=>[id,preset.label]);
