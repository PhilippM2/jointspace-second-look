const D2R = Math.PI / 180;
const M = [
  {id:1,name:'Shoulder pan',axis:'Vertical: turns the whole arm left and right',f:'1/345',l:'1/191',range:[-110,110],load:0,job:'Points the arm at the brick, the camera or a bin.',note:'Gravity does not load this joint because its axis is vertical. It only works against inertia while turning.'},
  {id:2,name:'Shoulder lift',axis:'Horizontal: tilts the whole arm forward and back',f:'1/345',l:'1/345',range:[-100,100],load:72,job:'Raises and lowers the entire arm.',note:'The hardest-working motor. Holding the arm stretched out uses about 72% of its stall torque on a 5 V supply, so it heats up first. Keep poses folded.'},
  {id:3,name:'Elbow flex',axis:'Horizontal: bends the forearm',f:'1/345',l:'1/191',range:[-96.8,96.8],load:39,job:'Sets how far and how low the gripper reaches.',note:'Second-highest gravity load, about 39% of stall in the worst pose.'},
  {id:4,name:'Wrist flex',axis:'Horizontal: tilts the gripper up and down',f:'1/345',l:'1/147',range:[-95,95],load:11,job:'Points the gripper straight down for a clean grasp.',note:'Light load. The leader arm uses a lower 1/147 ratio here so your hand can move it easily.'},
  {id:5,name:'Wrist roll',axis:'Along the forearm: spins the gripper',f:'1/345',l:'1/147',range:[-157,163],load:1,job:'Turns the held brick so the camera sees another face.',note:'Calibrated as a full-turn joint. This motor makes re-inspection possible: it reveals defects hidden on the back.'},
  {id:6,name:'Gripper',axis:'Opens and closes the moving jaw',f:'1/345',l:'1/147',range:[-10,100],load:0,job:'Grasps and releases the brick.',note:'LeRobot limits it to 50% torque and 50% current so it cannot burn out while squeezing a brick.'}
];
const view = document.getElementById('view');
const H = 420;
const renderer = new THREE.WebGLRenderer({antialias:true, alpha:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(view.clientWidth, H);
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(38, view.clientWidth / H, 0.1, 100);
cam.position.set(3.2, 3.6, 6.4);
const controls = new THREE.OrbitControls(cam, renderer.domElement);
controls.target.set(1.0, 1.0, 0);
controls.enableDamping = true;
controls.update();
scene.add(new THREE.HemisphereLight(0xffffff, 0x777777, 0.95));
const dl = new THREE.DirectionalLight(0xffffff, 0.75); dl.position.set(3, 6, 4); scene.add(dl);
const grid = new THREE.GridHelper(8, 16, 0x888780, 0xB4B2A9); grid.position.x = 1.2; scene.add(grid);

const matArm = new THREE.MeshStandardMaterial({color:0xEF9F27, roughness:0.6});
const matHorn = new THREE.MeshStandardMaterial({color:0xD3D1C7, roughness:0.4});
function box(w,h,d,mat,x,y,z){const m=new THREE.Mesh(new THREE.BoxGeometry(w,h,d),mat);m.position.set(x||0,y||0,z||0);return m;}
function label(n){
  const c=document.createElement('canvas');c.width=c.height=64;const g=c.getContext('2d');
  g.fillStyle='#D85A30';g.beginPath();g.arc(32,32,28,0,Math.PI*2);g.fill();
  g.fillStyle='#ffffff';g.font='500 34px sans-serif';g.textAlign='center';g.textBaseline='middle';g.fillText(String(n),32,34);
  const s=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(c),depthTest:false}));
  s.scale.set(0.22,0.22,0.22);s.renderOrder=10;return s;
}
const motors = [];
function motor(parent, idx, axis, pos){
  const g = new THREE.Group(); g.position.copy(pos); parent.add(g);
  const body = box(0.42,0.32,0.26,new THREE.MeshStandardMaterial({color:0x2C2C2A,roughness:0.5,emissive:0x000000}));
  body.userData.idx = idx; g.add(body);
  const horn = new THREE.Mesh(new THREE.CylinderGeometry(0.09,0.09,0.04,20), matHorn);
  if (axis==='z'){horn.rotation.x=Math.PI/2;horn.position.z=0.15;}
  else if (axis==='x'){horn.rotation.z=Math.PI/2;horn.position.x=0.23;}
  else {horn.position.y=0.18;}
  g.add(horn);
  const s = label(idx+1); s.position.set(0,0.34,0.16); g.add(s);
  motors[idx] = body; return g;
}

const base = new THREE.Group(); scene.add(base);
const baseMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.55,0.65,0.3,32), matArm); baseMesh.position.y = 0.15; base.add(baseMesh);
const board = box(0.5,0.05,0.38,new THREE.MeshStandardMaterial({color:0x0F6E56}),-1.0,0.03,0.6); scene.add(board);
motor(base, 0, 'y', new THREE.Vector3(0,0.3,0));
const pan = new THREE.Group(); pan.position.y = 0.3; base.add(pan);
pan.add(box(0.3,0.62,0.3,matArm,0,0.31,-0.05));
motor(pan, 1, 'z', new THREE.Vector3(0,0.62,0));
const lift = new THREE.Group(); lift.position.y = 0.62; pan.add(lift);
lift.add(box(0.22,1.16,0.18,matArm,0,0.58,0));
motor(lift, 2, 'z', new THREE.Vector3(0,1.16,0));
const elbow = new THREE.Group(); elbow.position.y = 1.16; lift.add(elbow);
elbow.add(box(1.35,0.18,0.16,matArm,0.675,0,0));
motor(elbow, 3, 'z', new THREE.Vector3(1.35,0,0));
const wf = new THREE.Group(); wf.position.x = 1.35; elbow.add(wf);
wf.add(box(0.64,0.16,0.16,matArm,0.32,0,0));
motor(wf, 4, 'x', new THREE.Vector3(0.64,0,0));
const roll = new THREE.Group(); roll.position.x = 0.64; wf.add(roll);
roll.add(box(0.36,0.14,0.2,matArm,0.3,0,0));
roll.add(box(0.5,0.05,0.07,matArm,0.7,-0.105,0));
motor(roll, 5, 'z', new THREE.Vector3(0.34,0.2,0));
const jaw = new THREE.Group(); jaw.position.set(0.48,0.105,0); roll.add(jaw);
jaw.add(box(0.48,0.05,0.07,matArm,0.24,0,0));
const anchor = new THREE.Object3D(); anchor.position.set(0.8,0,0); roll.add(anchor);

function setPose(q){pan.rotation.y=q[0];lift.rotation.z=q[1];elbow.rotation.z=q[2];wf.rotation.z=q[3];roll.rotation.x=q[4];jaw.rotation.z=q[5];}
const OPEN=0.55, SHUT=0.08;
const HOME=[0,0.35,-1.2,0.45,0,0.15];
const ABOVE=(p,g)=>[p,-0.35,0.39,-1.611,0,g];
const DOWN=(p,g)=>[p,-0.35,0.054,-1.275,0,g];
const INSPECT=(r)=>[0,0.1,-0.1,0,r,SHUT];
const BIN=(p,g)=>[p,-0.35,0.2095,-1.4305,0,g];
function anchorAt(q){setPose(q);scene.updateMatrixWorld(true);return anchor.getWorldPosition(new THREE.Vector3());}
const pickPos = anchorAt(DOWN(0,OPEN)); pickPos.y = 0.08;
const inspPos = anchorAt(INSPECT(0));
const goodBin = anchorAt(BIN(-1.0,OPEN)); goodBin.y = 0;
const badBin = anchorAt(BIN(1.0,OPEN)); badBin.y = 0;

function bin(p, color){
  const g=new THREE.Group(), m=new THREE.MeshStandardMaterial({color:color,roughness:0.7});
  g.add(box(0.6,0.03,0.6,m,0,0.015,0));
  g.add(box(0.6,0.16,0.03,m,0,0.08,0.3)); g.add(box(0.6,0.16,0.03,m,0,0.08,-0.3));
  g.add(box(0.03,0.16,0.6,m,0.3,0.08,0)); g.add(box(0.03,0.16,0.6,m,-0.3,0.08,0));
  g.position.copy(p); scene.add(g);
}
bin(goodBin, 0x639922); bin(badBin, 0xE24B4A);
const spot = box(0.34,0.01,0.34,new THREE.MeshStandardMaterial({color:0xB4B2A9}),pickPos.x,0.005,pickPos.z); scene.add(spot);
const camG = new THREE.Group(); camG.position.set(inspPos.x, inspPos.y, inspPos.z + 0.95); scene.add(camG);
camG.add(box(0.36,0.24,0.2,new THREE.MeshStandardMaterial({color:0x444441})));
const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.07,0.07,0.08,20), new THREE.MeshStandardMaterial({color:0x185FA5}));
lens.rotation.x = Math.PI/2; lens.position.z = -0.13; camG.add(lens);
const pole = box(0.05, inspPos.y, 0.05, new THREE.MeshStandardMaterial({color:0x888780}), 0, -inspPos.y/2, 0); camG.add(pole);

const busGeo = new THREE.BufferGeometry(); const busPts = new Float32Array(7*3);
busGeo.setAttribute('position', new THREE.BufferAttribute(busPts,3));
scene.add(new THREE.Line(busGeo, new THREE.LineBasicMaterial({color:0xD85A30})));
const tmp = new THREE.Vector3();
function updateBus(){
  board.getWorldPosition(tmp); tmp.toArray(busPts,0);
  for(let i=0;i<6;i++){motors[i].getWorldPosition(tmp); tmp.toArray(busPts,(i+1)*3);}
  busGeo.attributes.position.needsUpdate = true;
}

let brick=null; const dropped=[];
function makeBrick(def){
  const g=new THREE.Group(), m=new THREE.MeshStandardMaterial({color:0x378ADD,roughness:0.4});
  g.add(box(0.16,0.16,0.16,m));
  for(const sx of [-0.04,0.04]) for(const sz of [-0.04,0.04]){
    const s=new THREE.Mesh(new THREE.CylinderGeometry(0.026,0.026,0.03,12),m); s.position.set(sx,0.095,sz); g.add(s);}
  if(def){
    const km=new THREE.MeshStandardMaterial({color:0x2C2C2A});
    const a=box(0.11,0.014,0.006,km,-0.01,0.02,-0.082); a.rotation.z=0.6; g.add(a);
    const b=box(0.08,0.014,0.006,km,0.03,-0.03,-0.082); b.rotation.z=-0.5; g.add(b);
  }
  g.position.copy(pickPos); scene.add(g); return g;
}
function grab(){ if(brick) roll.attach(brick); }
function drop(defective){
  if(!brick) return; scene.attach(brick);
  const p=defective?badBin:goodBin;
  brick.position.set(p.x+(Math.random()-0.5)*0.25, 0.11, p.z+(Math.random()-0.5)*0.25);
  brick.rotation.set(0, Math.random()*3, 0);
  dropped.push(brick); brick=null;
  if(dropped.length>6){scene.remove(dropped.shift());}
}

let cyc=0, cur=HOME.slice(), from=cur.slice(), seq=[], si=0, t=0, playing=true, moving=[0,0,0,0,0,0];
function buildCycle(){
  const def = cyc%2===1; cyc++;
  const bp = def?1.0:-1.0;
  const s = [
    {to:ABOVE(0,OPEN),d:2.2,c:'Move above the brick. Pan (1), lift (2), elbow (3) and wrist flex (4) work together; the gripper (6) opens.'},
    {to:DOWN(0,OPEN),d:1.4,c:'Lower onto the brick. Elbow (3) and wrist flex (4) keep the gripper pointing straight down.'},
    {to:DOWN(0,SHUT),d:0.9,c:'Grasp. The gripper (6) closes, limited to 50% torque.',end:grab},
    {to:ABOVE(0,SHUT),d:1.2,c:'Lift the brick clear of the table: mostly elbow (3) and wrist flex (4).'},
    {to:INSPECT(0),d:2.0,c:'Present the brick to the inspection camera. Lift (2), elbow (3) and wrist flex (4) make the gripper horizontal.'},
    {to:INSPECT(0),d:1.4,c:def?'PatchCore score 0.53 on the front face: unsure. Look again instead of guessing.':'PatchCore score 0.18 on the front face: clearly good.'}
  ];
  if(def){
    s.push({to:INSPECT(Math.PI),d:2.0,c:'Wrist roll (5) turns the brick 180 degrees: its hidden back face now faces the camera.'});
    s.push({to:INSPECT(Math.PI),d:1.6,c:'Score 0.81 on the back face: defect found. One camera view alone would have missed it.'});
  }
  s.push({to:BIN(bp,SHUT),d:2.2,c:def?'Swing to the red defect bin, mostly with shoulder pan (1).':'Swing to the green good bin, mostly with shoulder pan (1).'});
  s.push({to:BIN(bp,OPEN),d:0.8,c:'Release. The gripper (6) opens.',end:()=>drop(def)});
  s.push({to:HOME,d:2.0,c:'Return to a folded home pose, which keeps the shoulder lift (2) lightly loaded.'});
  return {s, def};
}
const cap = document.getElementById('cap');
function phase(){const p=seq[si];cap.textContent=p.c;for(let j=0;j<6;j++)moving[j]=Math.abs(p.to[j]-from[j])>0.03?1:0;}
function startSeq(){const c=buildCycle();seq=c.s;si=0;t=0;from=cur.slice();brick=makeBrick(c.def);phase();}
function step(dt){
  if(!playing) return;
  const p=seq[si]; t+=dt;
  const tau=Math.min(t/p.d,1), k=10*tau**3-15*tau**4+6*tau**5;
  for(let j=0;j<6;j++) cur[j]=from[j]+(p.to[j]-from[j])*k;
  if(tau>=1){ if(p.end) p.end(); si++; t=0; from=cur.slice(); if(si>=seq.length) startSeq(); else phase(); }
}

let sel = 1;
const btnRow = document.getElementById('btns');
M.forEach((m,i)=>{const b=document.createElement('button');b.className='mb';b.textContent=m.id+' '+m.name;b.onclick=()=>select(i);btnRow.appendChild(b);});
const info = document.getElementById('info');
const sl = document.getElementById('sl'), slv = document.getElementById('slv'), manual = document.getElementById('manual');
function select(i){
  sel=i; const m=M[i];
  [...btnRow.children].forEach((b,k)=>b.classList.toggle('on',k===i));
  info.innerHTML = '<div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap"><h3 style="margin:0;font-size:16px;font-weight:500">Motor '+m.id+': '+m.name+'</h3><span style="font-size:12px;color:var(--text-secondary)">STS3215 servo, bus ID '+m.id+'</span></div>'+
  '<div class="kv" style="margin-top:10px">'+
  '<div>What it does</div><div>'+m.job+'</div>'+
  '<div>Rotation axis</div><div>'+m.axis+'</div>'+
  '<div>Gear ratio</div><div>Follower '+m.f+', leader '+m.l+'</div>'+
  '<div>Range (sim model)</div><div>'+m.range[0]+'° to '+m.range[1]+'°</div>'+
  '<div>Worst gravity load</div><div><div style="display:flex;align-items:center;gap:8px"><div class="bar" style="flex:1"><i style="width:'+Math.max(m.load,1)+'%"></i></div><span>'+m.load+'% of stall</span></div></div>'+
  '<div>Right now</div><div><span id="ang">0</span>, encoder <span id="stp">2048</span> of 4096 steps</div>'+
  '<div>Why it matters</div><div>'+m.note+'</div></div>';
  sl.min=m.range[0]; sl.max=m.range[1]; sl.step=0.5; sl.value=(cur[i]/D2R).toFixed(1);
  slv.textContent=sl.value+'°';
}
sl.addEventListener('input',()=>{cur[sel]=parseFloat(sl.value)*D2R;slv.textContent=sl.value+'°';});
const play = document.getElementById('play');
play.onclick=()=>{
  playing=!playing; play.textContent=playing?'Pause':'Play';
  manual.style.display=playing?'none':'flex';
  if(playing){from=cur.slice();t=0;phase();}
  else {cap.textContent='Paused. Drag the slider to move motor '+(sel+1)+' by hand, or click any motor in the scene.';sl.value=(cur[sel]/D2R).toFixed(1);slv.textContent=sl.value+'°';}
};

const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(); let down=null;
renderer.domElement.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY];});
renderer.domElement.addEventListener('pointerup',e=>{
  if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>5) return;
  const r=renderer.domElement.getBoundingClientRect();
  ndc.set(((e.clientX-r.left)/r.width)*2-1, -((e.clientY-r.top)/r.height)*2+1);
  ray.setFromCamera(ndc,cam);
  const hit=ray.intersectObjects(motors,false)[0];
  if(hit) select(hit.object.userData.idx);
});
window.addEventListener('resize',()=>{renderer.setSize(view.clientWidth,H);cam.aspect=view.clientWidth/H;cam.updateProjectionMatrix();});

setPose(HOME); startSeq(); select(1);
let last=performance.now(), acc=0;
function loop(now){
  const dt=Math.min((now-last)/1000,0.05); last=now;
  step(dt); setPose(cur);
  motors.forEach((m,i)=>{
    if(i===sel){m.material.emissive.setHex(0xD85A30);m.material.emissiveIntensity=0.75;}
    else if(playing&&moving[i]){m.material.emissive.setHex(0x993C1D);m.material.emissiveIntensity=0.5;}
    else m.material.emissive.setHex(0x000000);
  });
  updateBus(); controls.update(); renderer.render(scene,cam);
  acc+=dt; if(acc>0.1){acc=0;const d=cur[sel]/D2R;const a=document.getElementById('ang'),s=document.getElementById('stp');
    if(a){a.textContent=d.toFixed(1)+'°';s.textContent=String(Math.round(2048+d*4096/360));}}
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
