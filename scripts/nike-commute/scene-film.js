// All camera tiles and the reconstructed road image refer to the pre-action exposure.
const tiles = [
  ['FRONT WIDE', 640, 0],
  ['FRONT NARROW', 960, 0],
  ['LEFT PILLAR', 0, 360],
  ['RIGHT PILLAR', 320, 360],
  ['LEFT REPEATER', 960, 180],
  ['REAR', 640, 180],
  ['RIGHT REPEATER', 640, 360],
];
function drawReference(c, ref, x, y, w, h){
  c.save();c.beginPath();c.rect(x,y,w,h);c.clip();
  c.fillStyle='#182229';c.fillRect(x,y,w,h);
  c.translate(x+w/2,y+h*112/144);c.scale(w/28.8,-h/43.2);
  const path=pts=>{
    c.beginPath();pts.forEach(([px,pz],i)=>i?c.lineTo(px,pz):c.moveTo(px,pz));
  };
  c.fillStyle='#424f57';
  for(const p of ref.pavement){path(p);c.fill();}
  c.strokeStyle='#819199';c.lineWidth=.07;c.setLineDash([.6,.75]);
  for(const points of ref.laneLines){path(points);c.stroke();}
  c.setLineDash([]);
  for(const a of ref.actors){
    c.save();c.translate(...a.center);c.rotate(-a.axisDeg*Math.PI/180);
    c.fillStyle=a.kind==='pedestrian'||a.kind==='bike'?'#e6bc71':'#6b9eb7';
    c.fillRect(-a.widthM/2,-a.lengthM/2,a.widthM,a.lengthM);c.restore();
  }
  for(const head of ref.signals||[]){
    c.beginPath();c.arc(...head.center,.45,0,Math.PI*2);
    c.fillStyle=({green:'#48e798',amber:'#fbc144',red:'#ff5e56'})[head.aspect];c.fill();
  }
  c.fillStyle='#e0f4f3';c.fillRect(-.99,-2.33,1.98,4.66);
  c.restore();
}
export async function sceneFrame(canvas, sensors, nav, policy, info, endReason, reference=null) {
  const c = canvas.getContext('2d');
  const im = new Image();
  im.src = 'data:image/png;base64,' + policy.sceneImage;
  await im.decode();
  c.fillStyle = '#101820';
  c.fillRect(0, 0, 1600, 900);
  function text(line, x, y, size, color = '#eef3f4', weight = 550, maxWidth) {
    c.font = weight + ' ' + size + 'px system-ui';
    c.fillStyle = color;
    if (maxWidth) c.fillText(line, x, y, maxWidth);
    else c.fillText(line, x, y);
  }
  function tag(label, x, y) {
    c.font = '650 14px system-ui';
    c.fillStyle = 'rgba(12,21,29,.88)';
    c.fillRect(x + 8, y + 8, c.measureText(label).width + 18, 26);
    text(label, x + 17, y + 26, 14);
  }
  c.drawImage(sensors, 0, 0, 640, 360, 0, 0, 1024, 576);
  for(const head of policy.scene.signal?.heads||[]){
    const box=head.boxes['front-main'];
    if(!box)continue;
    const [x,y,w,h]=box.map(v=>v*1.6);
    c.strokeStyle=({green:'#48e798',amber:'#fbc144',red:'#ff5e56'})[head.aspect]||'#a9b4bc';
    c.lineWidth=head.onApproach?3:1;c.strokeRect(x-2,y-2,w+4,h+4);
  }
  tag('FRONT MAIN  /  ' + policy.playback + '×', 0, 0);
  c.fillStyle = 'rgba(12,21,29,.9)';
  c.fillRect(12, 506, 998, 58);
  text(Math.abs(policy.observationSpeed).toFixed(1) + ' mph', 27, 544, 24, '#f5f8f7', 650);
  text(policy.label.replaceAll('_', ' ').toUpperCase(), 185, 537, 22, '#7aefbf', 650);
  text(
    policy.interval?.authority === 'experiment' ? 'Paired intervention' : policy.preference ? 'D1: ' + policy.preference.replaceAll('_', ' ') :
      policy.interval?.authority === 'model' ? 'Continuing D1 maneuver' : 'Only feasible action',
    185,
    556,
    12,
    '#cfdbdd',
  );
  text(policy.summary, 405, 543, 18, '#d2dedc', 500, 584);
  for (const [i, [label, sx, sy]] of tiles.entries()) {
    const x = (i % 4) * 256,
      y = 584 + Math.floor(i / 4) * 151;
    c.drawImage(sensors, sx, sy, 320, 180, x, y, 254, 143);
    tag(label, x, y);
  }
  c.drawImage(nav, 768, 735, 254, 143);
  tag('OPERATOR NAV', 768, 735);
  text('RECONSTRUCTED ROAD', 1044, 35, 18, '#9ce2ce', 700);
  text(policy.scene.road, 1044, 70, 27, '#f3f6f7', 650, 530);
  const junction = policy.scene.junction;
  text(
    junction ? junction.streets.join(' / ') + '  ·  ' + Math.round(Math.abs(junction.distanceM)) +
      (junction.distanceM < 0 ? ' m behind' : ' m ahead') : policy.scene.location,
    1044,
    98,
    16,
    '#cad7dd',
    500,
    535,
  );
  c.fillStyle = '#1b222a';
  c.fillRect(1044, 115, 535, 570);
  if(reference){
    text('CAMERA ESTIMATE',1049,164,15,'#9ce2ce',650);
    text('OPERATOR REFERENCE',1319,164,15,'#dce4e7',650);
    c.drawImage(im,1049,181,255,382.5);
    drawReference(c,reference,1319,181,255,382.5);
    text('Vehicle forward ↑   ·   Same pose and scale',1049,601,16,'#b7c9ce');
    text('Reference is visible to the operator only.',1049,631,15,'#a4b7be');
  }else{
    c.drawImage(im,1119,115,380,570);
  }
  const legend = [
    ['#4c5963', 'Live road'],
    ['#45525a', 'Recent road'],
    ['#334048', 'Mapped road'],
    ['#e7f2ef', 'Seen line'],
  ];
  let lx = 1047;
  for (const [color, name] of legend) {
    c.fillStyle = color;
    c.fillRect(lx, 704, 15, 11);
    text(name, lx + 21, 715, 14, '#d3dbdd');
    lx += name.length * 7.5 + 40;
  }
  text('SIGNAL', 1045, 754, 12, '#a8bcc2');
  text('CROSSWALK', 1300, 754, 12, '#a8bcc2');
  const sig = policy.scene.signal;
  text(
    sig.clearingIntersection && !sig.committed ? 'Clearing intersection' : sig.aspect ? sig.aspect + (sig.mappedLineM == null ? '' : ' · line ' + sig.mappedLineM.toFixed(0) + ' m')
      : sig.observed || 'Unobserved',
    1045,
    780,
    17,
  );
  text(
    policy.scene.crosswalk ? 'Visible · ' + policy.scene.crosswalk.nearM.toFixed(1) + ' m' : 'Unobserved',
    1300,
    780,
    17,
  );
  text('FEASIBLE MANEUVERS', 1045, 817, 12, '#a8bcc2');
  text(policy.allowed.map((s) => s.replaceAll('_', ' ')).join('  /  '), 1045, 842, 17, '#b9edd9', 550, 530);
  text(
    'Burnside Bridge → Nike WHQ   ·   ' +
      (info.odometerM / 1609.344).toFixed(2) +
      ' mi   ·   ' +
      Math.floor(info.simSeconds / 60) +
      ':' +
      String(Math.floor(info.simSeconds) % 60).padStart(2, '0'),
    1045,
    879,
    15,
    '#c9d4d9',
  );
  if (endReason) {
    c.fillStyle = 'rgba(12,21,29,.93)';
    c.fillRect(150, 225, 730, 91);
    text(endReason, 174, 265, 24);
    text(
      info.collisions + ' collisions   ·   ' + info.contacts.peopleHit + ' people hit',
      174,
      296,
      18,
      '#b9edd9',
    );
  }
  return canvas.toDataURL('image/jpeg', 0.89).split(',')[1];
}
