const view = document.getElementById('view');
const H = 460;
const renderer = new THREE.WebGLRenderer({antialias:true, alpha:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(view.clientWidth, H);
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(40, view.clientWidth / H, 0.1, 100);
cam.position.set(1.6, 5.2, 8.4);
const controls = new THREE.OrbitControls(cam, renderer.domElement);
controls.target.set(-0.4, 0.7, 0.4);
controls.enableDamping = true;
controls.update();
scene.add(new THREE.HemisphereLight(0xffffff, 0x777777, 0.95));
const dl = new THREE.DirectionalLight(0xffffff, 0.7); dl.position.set(3, 6, 4); scene.add(dl);
const grid = new THREE.GridHelper(10, 20, 0x888780, 0xB4B2A9); grid.position.set(-0.6, 0, 0.4); scene.add(grid);

function box(w,h,d,mat,x,y,z){const m=new THREE.Mesh(new THREE.BoxGeometry(w,h,d),mat);m.position.set(x||0,y||0,z||0);return m;}
function std(c,r){return new THREE.MeshStandardMaterial({color:c,roughness:r===undefined?0.6:r});}
function tag(text, bg){
  const c=document.createElement('canvas'); c.width=320; c.height=72; const g=c.getContext('2d');
  g.font='500 30px sans-serif'; const w=Math.min(g.measureText(text).width+36,316);
  g.fillStyle=bg; const x=(320-w)/2, r=14;
  g.beginPath(); g.moveTo(x+r,8); g.lineTo(x+w-r,8); g.quadraticCurveTo(x+w,8,x+w,8+r); g.lineTo(x+w,64-r); g.quadraticCurveTo(x+w,64,x+w-r,64); g.lineTo(x+r,64); g.quadraticCurveTo(x,64,x,64-r); g.lineTo(x,8+r); g.quadraticCurveTo(x,8,x+r,8); g.fill();
  g.fillStyle='#ffffff'; g.textAlign='center'; g.textBaseline='middle'; g.fillText(text,160,37);
  const s=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(c),depthTest:false}));
  s.scale.set(1.25,0.28,1); s.renderOrder=10; return s;
}
const pickables = [];
function pickable(mesh, key){ mesh.userData.key = key; pickables.push(mesh); return mesh; }

const matArm = std(0xEF9F27), matHorn = std(0xD3D1C7,0.4);
const motors=[];
function motor(parent, axis, pos){
  const g=new THREE.Group(); g.position.copy(pos); parent.add(g);
  const body=box(0.42,0.32,0.26,std(0x2C2C2A,0.5)); pickable(body,'arm'); g.add(body);
  const horn=new THREE.Mesh(new THREE.CylinderGeometry(0.09,0.09,0.04,20),matHorn);
  if(axis==='z'){horn.rotation.x=Math.PI/2;horn.position.z=0.15;} else if(axis==='x'){horn.rotation.z=Math.PI/2;horn.position.x=0.23;} else horn.position.y=0.18;
  g.add(horn); motors.push(body); return g;
}
const base=new THREE.Group(); scene.add(base);
const baseMesh=new THREE.Mesh(new THREE.CylinderGeometry(0.55,0.65,0.3,32),matArm); baseMesh.position.y=0.15; base.add(pickable(baseMesh,'arm'));
motor(base,'y',new THREE.Vector3(0,0.3,0));
const pan=new THREE.Group(); pan.position.y=0.3; base.add(pan);
pan.add(pickable(box(0.3,0.62,0.3,matArm,0,0.31,-0.05),'arm'));
motor(pan,'z',new THREE.Vector3(0,0.62,0));
const lift=new THREE.Group(); lift.position.y=0.62; pan.add(lift);
lift.add(pickable(box(0.22,1.16,0.18,matArm,0,0.58,0),'arm'));
motor(lift,'z',new THREE.Vector3(0,1.16,0));
const elbow=new THREE.Group(); elbow.position.y=1.16; lift.add(elbow);
elbow.add(pickable(box(1.35,0.18,0.16,matArm,0.675,0,0),'arm'));
motor(elbow,'z',new THREE.Vector3(1.35,0,0));
const wf=new THREE.Group(); wf.position.x=1.35; elbow.add(wf);
wf.add(pickable(box(0.64,0.16,0.16,matArm,0.32,0,0),'arm'));
motor(wf,'x',new THREE.Vector3(0.64,0,0));
const roll=new THREE.Group(); roll.position.x=0.64; wf.add(roll);
roll.add(box(0.36,0.14,0.2,matArm,0.3,0,0));
roll.add(box(0.5,0.05,0.07,matArm,0.7,-0.105,0));
motor(roll,'z',new THREE.Vector3(0.34,0.2,0));
const jaw=new THREE.Group(); jaw.position.set(0.48,0.105,0); roll.add(jaw);
jaw.add(box(0.48,0.05,0.07,matArm,0.24,0,0));
const anchor=new THREE.Object3D(); anchor.position.set(0.8,0,0); roll.add(anchor);
const armTag=tag('SO-101 follower','#854F0B'); armTag.position.set(0,2.55,-0.2); scene.add(armTag);

function setPose(q){pan.rotation.y=q[0];lift.rotation.z=q[1];elbow.rotation.z=q[2];wf.rotation.z=q[3];roll.rotation.x=q[4];jaw.rotation.z=q[5];}
const OPEN=0.55, SHUT=0.08;
const HOME=[0,0.35,-1.2,0.45,0,0.15];
const ABOVE=(p,g)=>[p,-0.35,0.39,-1.611,0,g];
const DOWN=(p,g)=>[p,-0.35,0.054,-1.275,0,g];
const INSPECT=(r)=>[0,0.1,-0.1,0,r,SHUT];
const BIN=(p,g)=>[p,-0.35,0.2095,-1.4305,0,g];
function anchorAt(q){setPose(q);scene.updateMatrixWorld(true);return anchor.getWorldPosition(new THREE.Vector3());}
const pickPos=anchorAt(DOWN(0,OPEN)); pickPos.y=0.08;
const inspPos=anchorAt(INSPECT(0));
const goodBin=anchorAt(BIN(-1.0,OPEN)); goodBin.y=0;
const badBin=anchorAt(BIN(1.0,OPEN)); badBin.y=0;
function bin(p,color,label,bg){
  const g=new THREE.Group(), m=std(color,0.7);
  g.add(box(0.6,0.03,0.6,m,0,0.015,0));
  g.add(box(0.6,0.16,0.03,m,0,0.08,0.3)); g.add(box(0.6,0.16,0.03,m,0,0.08,-0.3));
  g.add(box(0.03,0.16,0.6,m,0.3,0.08,0)); g.add(box(0.03,0.16,0.6,m,-0.3,0.08,0));
  g.position.copy(p); scene.add(g);
  const t=tag(label,bg); t.scale.set(0.95,0.21,1); t.position.set(p.x,0.5,p.z); scene.add(t);
}
bin(goodBin,0x378ADD,'Good bin','#185FA5'); bin(badBin,0xD85A30,'Defect bin','#993C1D');
scene.add(box(0.34,0.01,0.34,std(0xB4B2A9),pickPos.x,0.005,pickPos.z));

const camG=new THREE.Group(); camG.position.set(inspPos.x,inspPos.y,inspPos.z+0.95); scene.add(camG);
camG.add(pickable(box(0.36,0.24,0.2,std(0x444441)),'insp'));
const lens=new THREE.Mesh(new THREE.CylinderGeometry(0.07,0.07,0.08,20),std(0x185FA5)); lens.rotation.x=Math.PI/2; lens.position.z=-0.13; camG.add(lens);
camG.add(box(0.05,inspPos.y,0.05,std(0x888780),0,-inspPos.y/2,0));
const inspTag=tag('Inspection webcam','#444441'); inspTag.position.set(camG.position.x+0.2,camG.position.y+0.42,camG.position.z); scene.add(inspTag);

const ovG=new THREE.Group(); ovG.position.set(-0.9,3.0,1.9); scene.add(ovG);
ovG.add(pickable(box(0.42,0.18,0.18,std(0x444441)),'policy'));
const ovLens=new THREE.Mesh(new THREE.CylinderGeometry(0.06,0.06,0.06,16),std(0x185FA5)); ovLens.rotation.x=Math.PI/2; ovLens.position.z=-0.11; ovG.add(ovLens);
ovG.lookAt(0.6,0.3,0);
const ovPole=box(0.05,3.0,0.05,std(0x888780),-0.9,1.5,1.9); scene.add(ovPole);
const ovTag=tag('Overview camera','#444441'); ovTag.position.set(-0.9,3.42,1.9); scene.add(ovTag);

const busBoard=pickable(box(0.5,0.05,0.38,std(0x0F6E56),-1.0,0.03,0.6),'bus'); scene.add(busBoard);
const busTag=tag('Bus adapter','#085041'); busTag.scale.set(0.95,0.21,1); busTag.position.set(-1.0,0.32,0.6); scene.add(busTag);
const busGeo=new THREE.BufferGeometry(); const busPts=new Float32Array(7*3);
busGeo.setAttribute('position',new THREE.BufferAttribute(busPts,3));
scene.add(new THREE.Line(busGeo,new THREE.LineBasicMaterial({color:0xD85A30})));
const tmp=new THREE.Vector3();
function updateBus(){busBoard.getWorldPosition(tmp);tmp.toArray(busPts,0);for(let i=0;i<6;i++){motors[i].getWorldPosition(tmp);tmp.toArray(busPts,(i+1)*3);}busGeo.attributes.position.needsUpdate=true;}

const LP=new THREE.Vector3(-2.9,0,1.5);
const laptop=new THREE.Group(); laptop.position.copy(LP); laptop.rotation.y=0.5; scene.add(laptop);
laptop.add(box(1.5,0.06,1.0,std(0x5F5E5A,0.5),0,0.03,0));
const lid=new THREE.Group(); lid.position.set(0,0.06,-0.5); lid.rotation.x=-0.3; laptop.add(lid);
lid.add(box(1.5,0.95,0.04,std(0x444441,0.5),0,0.475,0));
lid.add(box(1.38,0.83,0.01,std(0x26215C,0.4),0,0.475,0.025));
const chipDefs=[{key:'cpu',name:'CPU',x:-0.45,c:0x5F5E5A},{key:'igpu',name:'iGPU',x:0,c:0x0F6E56},{key:'npu',name:'NPU',x:0.45,c:0x993C1D}];
const chips={};
chipDefs.forEach(d=>{
  const m=new THREE.MeshStandardMaterial({color:d.c,roughness:0.4,emissive:0x000000});
  const b=pickable(box(0.34,0.1,0.34,m,d.x,0.11,0.18),d.key); laptop.add(b); chips[d.key]=b;
  const t=tag(d.name,'#3C3489'); t.scale.set(0.62,0.14,1); t.position.set(d.x,0.36,0.18); laptop.add(t);
});
pickable(lid.children[1],'cpu');
const lapTag=tag('Intel Core Ultra laptop','#3C3489'); lapTag.position.set(LP.x,1.55,LP.z-0.2); scene.add(lapTag);

const MP=new THREE.Vector3(-3.1,0,-0.9);
const mon=new THREE.Group(); mon.position.copy(MP); mon.rotation.y=0.75; scene.add(mon);
mon.add(box(0.5,0.04,0.35,std(0x444441),0,0.02,0));
mon.add(box(0.08,0.9,0.08,std(0x444441),0,0.45,0));
mon.add(box(1.9,1.2,0.07,std(0x2C2C2A),0,1.45,0));
const sc=document.createElement('canvas'); sc.width=640; sc.height=400; const sg=sc.getContext('2d');
const stex=new THREE.CanvasTexture(sc);
const screen=new THREE.Mesh(new THREE.PlaneGeometry(1.78,1.1),new THREE.MeshBasicMaterial({map:stex}));
screen.position.set(0,1.45,0.04); mon.add(pickable(screen,'dash'));
const monTag=tag('Live dashboard','#444441'); monTag.position.set(MP.x,2.4,MP.z); scene.add(monTag);

const stats={n:0,def:0,esc:0,last:'waiting',score:'–',looks:0,stage:'Act'};
function drawScreen(){
  sg.fillStyle='#0E1116'; sg.fillRect(0,0,640,400);
  sg.fillStyle='#E6EDF3'; sg.font='500 30px sans-serif'; sg.textAlign='left'; sg.fillText('Brick inspection cell',28,52);
  sg.fillStyle='#9AA4AF'; sg.font='22px sans-serif'; sg.fillText('Stage: '+stats.stage,28,90);
  const col=stats.last==='DEFECTIVE'?'#FF9A4D':(stats.last==='GOOD'?'#5B9DFF':'#9AA4AF');
  sg.fillStyle=col; sg.font='500 62px sans-serif'; sg.fillText(stats.last.toUpperCase(),28,180);
  sg.fillStyle='#C9D1D9'; sg.font='24px sans-serif'; sg.fillText('Max score '+stats.score+'   ·   looks '+stats.looks,28,226);
  const k=[['Sorted',String(stats.n)],['Defects',String(stats.def)],['Escaped',String(stats.esc)]];
  k.forEach((v,i)=>{const x=28+i*200; sg.fillStyle='#161B22'; sg.fillRect(x,262,180,110); sg.fillStyle='#9AA4AF'; sg.font='20px sans-serif'; sg.fillText(v[0],x+16,296); sg.fillStyle='#E6EDF3'; sg.font='500 44px sans-serif'; sg.fillText(v[1],x+16,350);});
  stex.needsUpdate=true;
}
drawScreen();

function chipWorld(k){return chips[k].getWorldPosition(new THREE.Vector3());}
function cable(a,b,color,h){
  const mid=a.clone().add(b).multiplyScalar(0.5); mid.y+=h;
  const curve=new THREE.QuadraticBezierCurve3(a,mid,b);
  const geo=new THREE.BufferGeometry().setFromPoints(curve.getPoints(40));
  scene.add(new THREE.Line(geo,new THREE.LineBasicMaterial({color:color,transparent:true,opacity:0.55})));
  const dots=[]; for(let i=0;i<3;i++){const d=new THREE.Mesh(new THREE.SphereGeometry(0.05,12,12),new THREE.MeshBasicMaterial({color:color})); d.visible=false; scene.add(d); dots.push(d);}
  return {curve,dots,on:false,t:0};
}
scene.updateMatrixWorld(true);
const C={
  insp: cable(new THREE.Vector3(camG.position.x,0.02,camG.position.z), chipWorld('npu'), 0xD85A30, 0.9),
  ov:   cable(new THREE.Vector3(-0.9,0.02,1.9), chipWorld('igpu'), 0x1D9E75, 0.7),
  bus:  cable(chipWorld('cpu'), new THREE.Vector3(-1.0,0.06,0.6), 0x534AB7, 0.6),
  dash: cable(chipWorld('cpu'), new THREE.Vector3(MP.x,0.9,MP.z), 0x378ADD, 0.8)
};

let brick=null; const dropped=[];
function makeBrick(def){
  const g=new THREE.Group(), m=std(0x378ADD,0.4);
  g.add(box(0.16,0.16,0.16,m));
  for(const sx of [-0.04,0.04]) for(const sz of [-0.04,0.04]){const s=new THREE.Mesh(new THREE.CylinderGeometry(0.026,0.026,0.03,12),m); s.position.set(sx,0.095,sz); g.add(s);}
  if(def){const km=std(0x2C2C2A); const a=box(0.11,0.014,0.006,km,-0.01,0.02,-0.082); a.rotation.z=0.6; g.add(a); const b=box(0.08,0.014,0.006,km,0.03,-0.03,-0.082); b.rotation.z=-0.5; g.add(b);}
  g.position.copy(pickPos); scene.add(g); return g;
}
function grab(){ if(brick) roll.attach(brick); }
function drop(defective){
  if(!brick) return; scene.attach(brick);
  const p=defective?badBin:goodBin;
  brick.position.set(p.x+(Math.random()-0.5)*0.25,0.11,p.z+(Math.random()-0.5)*0.25); brick.rotation.set(0,Math.random()*3,0);
  dropped.push(brick); brick=null; if(dropped.length>6) scene.remove(dropped.shift());
}

const STAGES={act:{label:'Act',chip:'igpu',cables:['ov','bus']},see:{label:'See',chip:'npu',cables:['insp']},think:{label:'Think',chip:'cpu',cables:['dash']}};
let cyc=0, cur=HOME.slice(), from=cur.slice(), seq=[], si=0, t=0, playing=true;
function buildCycle(){
  const def=cyc%2===1; cyc++; const bp=def?1.0:-1.0;
  const s=[
    {to:ABOVE(0,OPEN),d:2.0,st:'act',c:'Act · The ACT policy on the iGPU reads the overview camera and sends joint targets through the CPU to the bus adapter.'},
    {to:DOWN(0,OPEN),d:1.3,st:'act',c:'Act · Lower onto the brick. Six goal positions go out in one sync-write packet at 1 Mbps.'},
    {to:DOWN(0,SHUT),d:0.9,st:'act',c:'Act · Grasp. The gripper is limited to 50% torque.',end:grab},
    {to:INSPECT(0),d:2.2,st:'act',c:'Act · Present the brick to the inspection webcam.'},
    {to:INSPECT(0),d:1.6,st:'see',c:def?'See · The webcam frame goes to PatchCore on the NPU: score 0.53, inside the unsure band.':'See · The webcam frame goes to PatchCore on the NPU: score 0.18, clearly good.',end:()=>{stats.looks=1;stats.score=def?'0.53':'0.18';}}
  ];
  if(def){
    s.push({to:INSPECT(0),d:1.0,st:'think',c:'Think · decide() on the CPU: unsure and looks remain, so the verdict is ROTATE.'});
    s.push({to:INSPECT(Math.PI),d:2.0,st:'act',c:'Act · Wrist roll turns the brick 180°, showing its hidden back face.'});
    s.push({to:INSPECT(Math.PI),d:1.6,st:'see',c:'See · Second look on the NPU: score 0.81, defect found.',end:()=>{stats.looks=2;stats.score='0.81';}});
  }
  s.push({to:INSPECT(def?Math.PI:0),d:1.1,st:'think',c:def?'Think · decide() returns DEFECTIVE. The CPU logs the brick to SQLite and pushes it to the dashboard.':'Think · decide() returns GOOD. The CPU logs the brick to SQLite and pushes it to the dashboard.',end:()=>{stats.last=def?'DEFECTIVE':'GOOD';stats.n++;if(def)stats.def++;}});
  s.push({to:BIN(bp,SHUT),d:2.1,st:'act',c:def?'Act · Carry it to the defect bin.':'Act · Carry it to the good bin.'});
  s.push({to:BIN(bp,OPEN),d:0.8,st:'act',c:'Act · Release.',end:()=>drop(def)});
  s.push({to:HOME,d:1.8,st:'act',c:'Act · Return home, ready for the next brick.'});
  return {s,def};
}
const cap=document.getElementById('cap');
const pills=document.querySelectorAll('.pill');
function phase(){
  const p=seq[si]; cap.textContent=p.c; const S=STAGES[p.st]; stats.stage=S.label; drawScreen();
  Object.keys(C).forEach(k=>{C[k].on=S.cables.indexOf(k)>=0;});
  pills.forEach(el=>el.classList.toggle('on',el.dataset.st===p.st));
  Object.keys(chips).forEach(k=>{const m=chips[k].material; if(k===S.chip){m.emissive.setHex(0xEF9F27);m.emissiveIntensity=0.8;} else m.emissive.setHex(0x000000);});
}
function startSeq(){const c=buildCycle();seq=c.s;si=0;t=0;from=cur.slice();brick=makeBrick(c.def);stats.looks=0;stats.score='–';phase();}
function step(dt){
  if(!playing) return;
  const p=seq[si]; t+=dt;
  const tau=Math.min(t/p.d,1), k=10*tau**3-15*tau**4+6*tau**5;
  for(let j=0;j<6;j++) cur[j]=from[j]+(p.to[j]-from[j])*k;
  if(tau>=1){ if(p.end){p.end();drawScreen();} si++; t=0; from=cur.slice(); if(si>=seq.length) startSeq(); else phase(); }
}
function stepCables(dt){
  Object.values(C).forEach(cb=>{
    cb.t=(cb.t+dt*0.7)%1;
    cb.dots.forEach((d,i)=>{d.visible=cb.on&&playing; if(d.visible) d.position.copy(cb.curve.getPoint((cb.t+i/3)%1));});
  });
}

const INFO={
  insp:{t:'Inspection webcam',s:'USB webcam, 1280×720',rows:[['Role','Sees each face the arm presents. Separate from the policy cameras so its view never changes.'],['Setup','Exposure, gain, white balance and focus locked with v4l2-ctl. Fixed ROI crop. Plain backdrop.'],['Feeds','PatchCore on the NPU (red packets).'],['Why it matters','Anomaly detection only works if "normal" looks identical every time. Lighting drift causes false defects.']]},
  policy:{t:'Overview camera',s:'Policy camera (plus wrist camera if the kit has one)',rows:[['Role','Gives the ACT policy its view of the table and the brick.'],['Feeds','ACT on the iGPU (green packets), at the policy rate.'],['Hardware','RealSense D415 or a USB camera, whichever the event kit provides.'],['Why it matters','The policy was trained on this exact viewpoint. Move the camera and the policy degrades.']]},
  cpu:{t:'CPU',s:'Intel Core Ultra Series 3',rows:[['Runs','sorter.py: the state machine, decide(), camera capture, serial bus I/O, FastAPI + WebSocket, SQLite logging.'],['Owns','/dev/ttyACM0. The only process that talks to the servos.'],['Packets','Purple to the bus adapter, blue to the dashboard.'],['Why here','Branchy control logic and I/O, under a millisecond per decision. No accelerator needed.']]},
  igpu:{t:'iGPU',s:'Intel Arc integrated graphics',rows:[['Runs','ACT policy through OpenVINO.'],['Output','A chunk of future joint targets per inference; temporal ensembling smooths them.'],['Reference','About 2.7 ms per chunk on Junction 2026 hardware. Measure yours.'],['Why here','A transformer with many matrix multiplies: GPU work.']]},
  npu:{t:'NPU',s:'Intel AI Boost',rows:[['Runs','PatchCore (Anomalib) through OpenVINO, static 1×3×256×256 input, compiled model cached.'],['Output','One anomaly score per face, plus a heatmap.'],['Reference','About 182 ms per look on Junction hardware. Slower than the GPU for PatchCore.'],['Why here','Low power, and it keeps the iGPU free for the policy, so seeing never waits for acting.']]},
  bus:{t:'Bus adapter',s:'Waveshare serial bus servo board',rows:[['Link','USB to half-duplex TTL serial at 1 Mbps. Appears as /dev/ttyACM0.'],['Packets','Sync-write: six goal positions in one packet. Sync-read: position, load, temperature.'],['Wiring','Daisy chain through all six servos (orange line).'],['Watch out','Jumpers on B for USB. Only one process may open the port.']]},
  arm:{t:'SO-101 follower arm',s:'6× Feetech STS3215, 1/345 gearing',rows:[['Sensing','12-bit magnetic encoder per joint: 4096 steps per turn.'],['Control','Each servo runs its own PID to the goal position.'],['Key joint','Wrist roll makes re-inspection possible: it shows the camera the hidden faces.'],['Limits','Shoulder lift works hardest. Keep poses folded.']]},
  dash:{t:'Live dashboard',s:'Browser, fed over WebSocket',rows:[['Shows','KPIs with confidence ranges, live camera, verdict with reason, Intel chip map, arm health.'],['Data','The CPU publishes an event per stage. The dashboard only watches; it never controls.'],['Later','Metabase reads the same SQLite file for analysis after the runs.'],['For judges','Every number on screen comes from a real logged run.']]}
};
const info=document.getElementById('info'), btnRow=document.getElementById('btns');
const ORDER=['insp','policy','cpu','igpu','npu','bus','arm','dash'];
ORDER.forEach(k=>{const b=document.createElement('button');b.className='mb';b.textContent=INFO[k].t;b.dataset.k=k;b.onclick=()=>select(k);btnRow.appendChild(b);});
function select(k){
  const d=INFO[k];
  [...btnRow.children].forEach(b=>b.classList.toggle('on',b.dataset.k===k));
  info.innerHTML='<div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap"><h3 style="margin:0;font-size:16px;font-weight:500">'+d.t+'</h3><span style="font-size:12px;color:var(--text-secondary)">'+d.s+'</span></div><div class="kv" style="margin-top:10px">'+d.rows.map(r=>'<div>'+r[0]+'</div><div>'+r[1]+'</div>').join('')+'</div>';
}
const play=document.getElementById('play');
play.onclick=()=>{playing=!playing;play.textContent=playing?'Pause':'Play';if(playing){from=cur.slice();t=0;phase();}};

const ray=new THREE.Raycaster(), ndc=new THREE.Vector2(); let down=null;
renderer.domElement.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY];});
renderer.domElement.addEventListener('pointerup',e=>{
  if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>5) return;
  const r=renderer.domElement.getBoundingClientRect();
  ndc.set(((e.clientX-r.left)/r.width)*2-1,-((e.clientY-r.top)/r.height)*2+1);
  ray.setFromCamera(ndc,cam);
  const hit=ray.intersectObjects(pickables,false)[0];
  if(hit) select(hit.object.userData.key);
});
window.addEventListener('resize',()=>{renderer.setSize(view.clientWidth,H);cam.aspect=view.clientWidth/H;cam.updateProjectionMatrix();});

setPose(HOME); startSeq(); select('npu');
let last=performance.now();
function loop(now){
  const dt=Math.min((now-last)/1000,0.05); last=now;
  step(dt); setPose(cur); stepCables(dt); updateBus(); controls.update(); renderer.render(scene,cam);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
