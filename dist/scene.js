import * as T from './three.module.js';
import {OrbitControls} from './OrbitControls.js';
import {SVGRenderer} from './SVGRenderer.js';

const host=document.getElementById('view'),scene=new T.Scene();
let renderer, vector=false;
try {renderer=new T.WebGLRenderer({antialias:true,alpha:true,powerPreference:'low-power'});renderer.setPixelRatio(Math.min(2,devicePixelRatio));renderer.setClearColor(0x000000,0);}
catch {renderer=new SVGRenderer();renderer.setQuality('low');renderer.setClearColor(0x241e2c,1);vector=true;}
host.append(renderer.domElement);
renderer.domElement.setAttribute('aria-label','Rotatable exploded view of the decoder. All components can also be selected in the inspector.');
const camera=new T.OrthographicCamera(-9,9,9,-9,.1,180),controls=new OrbitControls(camera,renderer.domElement);
controls.minZoom=.65;controls.maxZoom=7;controls.enableDamping=false;controls.maxPolarAngle=Math.PI*.91;
controls.target.set(0,0,0);
scene.add(new T.HemisphereLight(0xebfff5,0x697975,2));
const key=new T.DirectionalLight(0xffeedb,2.4);key.position.set(6,12,8);scene.add(key);
const fill=new T.DirectionalLight(0x87d9d4,1.3);fill.position.set(-6,4,-3);scene.add(fill);
const unit=new T.BoxGeometry(1,1,1),sphere=new T.IcosahedronGeometry(1,0), materials=new Map();
function material(color,emissive=false){const k=color+emissive;if(!materials.has(k)) materials.set(k,emissive?new T.MeshBasicMaterial({color}):new T.MeshStandardMaterial({color,metalness:.28,roughness:.43}));return materials.get(k);}
function block(parent,x,y,z,w,h,d,col,bright=false){const m=new T.Mesh(unit,material(col,bright));m.position.set(x,y,z);m.scale.set(w,h,d);parent.add(m);return m;}
function stroke(parent,coords,col){const g=new T.BufferGeometry().setFromPoints(coords.map(v=>new T.Vector3(...v)));parent.add(new T.Line(g,new T.LineBasicMaterial({color:col})));}
function ring(parent,w,d,y,col){stroke(parent,[[-w,y,-d],[w,y,-d],[w,y,d],[-w,y,d],[-w,y,-d]],col);}
function bead(parent,x,y,z,r,col){const m=new T.Mesh(sphere,material(col,true));m.position.set(x,y,z);m.scale.setScalar(r);parent.add(m);}
const nodes=[],targets=[],attentionTiles=[];let compact=false;const positions=parts.map((p,i)=>-6.55+i*.72+(i>=2?.29:0)+(i>=9?.5:0)+(i>=16?.32:0));
const dark='#393344', nickel='#978da1';
parts.forEach((p,i)=>{
 const g=new T.Group();g.userData.index=i;g.position.y=positions[i];scene.add(g);nodes.push(g);
 const c=p.color;let w=2.15,d=.88;
 if(p.name.includes('norm')||p.name.includes('Norm')){w=1.83;d=.68;
   block(g,0,0,0,w*2,.09,d*2,dark);ring(g,w,d,.065,c);
   for(let j=0;j<8;j++)block(g,(j-3.5)*.4,.09,0,.24,.055,.85,c);
 }else if(p.name.includes('residual')){w=2.38;d=.94;
   ring(g,w,d,0,c);block(g,0,0,d,w*2,.10,.10,c);block(g,-w,0,0,.10,.10,2*d,c);
   stroke(g,[[w-.2,0,-d],[w+.28,0,-d],[w+.28,-1.62,-d],[w-.25,-1.62,-d]],c);
   bead(g,w+.28,0,-d,.09,c);
 }else if(p.name.includes('Query')){for(let j=0;j<3;j++){const x=(j-1)*1.44;
   block(g,x,0,0,1.25,.18,1.4,dark);for(let n=0;n<4;n++)block(g,x,.13,(n-1.5)*.27,1,.05,.11,['#7bdacf','#96c7ed','#dca985'][j]);}
 }else if(p.name==='Causal attention'){for(let h=0;h<2;h++){const x=(h-.5)*2.12;
   block(g,x,0,0,1.94,.17,1.65,dark);
   for(let j=0;j<5;j++)for(let k=0;k<=j;k++){const b=i===4?0:1;
     const tile=block(g,x+(j-2)*.31,.13,(k-2)*.26,.22,.07,.17,c,true); attentionTiles.push({tile,b,h,j,k});}
 }}else if(p.name==='Feed-forward network'){block(g,0,-.08,0,4.4,.12,1.72,dark);
   for(let j=0;j<16;j++){const x=(j-7.5)*.256;block(g,x,.08,0,.12,.32,1.5,c);}
 }else if(i===17){for(let j=0;j<25;j++){let x=(j-12)*.17;block(g,x,.1*Math.cos(j*.45),0,.115,.35+.19*Math.cos(j*.45),1.2,c);}}
 else{block(g,0,-.06,0,4.35,.14,1.75,dark);for(let j=0;j<8;j++){const x=(j-3.5)*.49;block(g,x,.09,0,.39,.14,1.35,c);if(!vector)for(let k=0;k<4;k++)bead(g,x,.19,(k-1.5)*.27,.045,'#fff4d8');}}
 for(const x of [-2.27,2.27]){block(g,x,0,.91,.16,.13,.16,nickel);}
 g.traverse(o=>{if(o.isMesh){o.userData.index=i;targets.push(o);}});
});
const floor=positions[0]-.55;
block(scene,0,floor-.13,0,5.75,.25,2.9,'#4a4252');ring(scene,2.88,1.46,floor+.015,'#9bb2a0');
for(const x of [-2.64,2.64])for(const z of [-1.14,1.14]){
 stroke(scene,[[x,floor,z],[x,positions.at(-1)+.33,z]],'#60576a');bead(scene,x,positions.at(-1)+.33,z,.055,'#b3c9b5');
}
const grid=new T.GridHelper(20,20,0x4c6056,0x30443a);grid.material.color.set('#4c4457');grid.position.y=floor-.29;scene.add(grid);
const halo=new T.Group();ring(halo,2.59,1.13,.02,'#efffcb');for(const x of [-2.59,2.59])for(const z of [-1.13,1.13])bead(halo,x,.02,z,.065,'#f3ffd1');scene.add(halo);
for(const item of [...nodes,halo])item.scale.set(1.48,1,1.35);
for(const object of scene.children){if(!nodes.includes(object)&&object!==halo&&object!==grid&& !object.isLight){object.scale.x*=1.48;object.scale.z*=1.35;object.position.x*=1.48;object.position.z*=1.35;}}
// World-space arrows follow the assembly as it orbits or changes spacing.
const flowRail=new T.Group();
scene.add(flowRail);
const flowColor='#ffd186', shaft=new T.CylinderGeometry(.026,.026,1,8);
const rail=new T.Mesh(shaft,material(flowColor,true));
flowRail.add(rail);
const tips=[0,2,5,9,12,16,17].map(index=>{
 const cone=new T.Mesh(new T.ConeGeometry(.15,.43,8),material(flowColor,true));
 flowRail.add(cone);return {index,cone};
});
const flowCursor=new T.Mesh(new T.OctahedronGeometry(.17),material('#fff3cd',true));
flowRail.add(flowCursor);
flowRail.position.set(-4.05,0,1.15);
function updateFlowRail(){
 const bottom=nodes[0].position.y,top=nodes.at(-1).position.y;
 rail.position.y=(bottom+top)/2;rail.scale.y=top-bottom;
 for(const {index,cone} of tips)cone.position.y=nodes[index].position.y;
 flowCursor.position.y=nodes[selected].position.y;
}
function refreshTiles(){for(const {tile,b,h,j,k} of attentionTiles){
 const offset=Math.max(0,snapshot.tokens.length-5);
 const share=snapshot.tape[b].allWeights[j+offset]?.[h]?.[k+offset];tile.visible=share!==undefined;
 if(tile.visible){const c=new T.Color('#2e3946').lerp(new T.Color('#63eee0'),Math.sqrt(share));tile.material=material('#'+c.getHexString(),true);}
}}
refreshTiles();
const pin=document.getElementById('pin');
function paint(){
 updateFlowRail();
 const layer=nodes[selected];halo.position.y=layer.position.y;
 renderer.render(scene,camera);
 for(const [id,index] of [['blockOne',5],['blockTwo',12]]){const el=document.getElementById(id);const v=new T.Vector3(-3.9,nodes[index].position.y,0).project(camera);el.style.left=Math.max(8,Math.min(host.clientWidth-90,(1+v.x)*host.clientWidth/2-74))+'px';el.style.top=(1-v.y)*host.clientHeight/2+'px';el.hidden=camera.zoom>1.5;}
 const v=new T.Vector3(3.82,layer.position.y,1.4).project(camera);
 const x=(v.x+1)*host.clientWidth/2,y=(1-v.y)*host.clientHeight/2;
 pin.textContent=parts[selected].name;pin.style.left=Math.max(4,Math.min(host.clientWidth-pin.offsetWidth-12,x))+'px';pin.style.top=Math.max(51,Math.min(host.clientHeight-55,y))+'px';
}
function reset(){camera.position.set(11,5.5,17);controls.target.set(0,0,0);camera.zoom=1;camera.updateProjectionMatrix();controls.update();paint();}
function resize(){const w=host.clientWidth,h=host.clientHeight;if(!w||!h)return;const half=Math.max(8.35,4.25*h/w);camera.top=half;camera.bottom=-half;camera.right=half*w/h;camera.left=-camera.right;camera.updateProjectionMatrix();renderer.setSize(w,h);paint();}
function zoom(f){camera.zoom=Math.max(.65,Math.min(7,camera.zoom*f));camera.updateProjectionMatrix();paint();}
controls.addEventListener('change',paint);
document.getElementById('resetCam').onclick=reset;
document.getElementById('zoomIn').onclick=()=>zoom(1.25);document.getElementById('zoomOut').onclick=()=>zoom(.8);
function focus(){const y=nodes[selected].position.y, offset=camera.position.clone().sub(controls.target);controls.target.set(0,y,0);camera.position.copy(controls.target).add(offset);camera.zoom=2.3;camera.updateProjectionMatrix();controls.update();paint();}
document.getElementById('focusCam').onclick=focus;
const ray=new T.Raycaster();let down;
host.addEventListener('pointerdown',e=>down=[e.clientX,e.clientY]);
host.addEventListener('pointerup',e=>{if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>5)return;const r=host.getBoundingClientRect();ray.setFromCamera(new T.Vector2((e.clientX-r.left)/r.width*2-1,1-(e.clientY-r.top)/r.height*2),camera);const hit=ray.intersectObjects(targets,false)[0];if(hit)pick(hit.object.userData.index);});
document.getElementById('spacing').onclick=e=>{
 compact=!compact;e.target.setAttribute('aria-pressed',String(compact));e.target.textContent=compact?'Expand layers':'Compact layers';
 nodes.forEach((g,i)=>g.position.y=positions[0]+(positions[i]-positions[0])*(compact?.66:1));
 if(compact){camera.position.y-=2;controls.target.y-=2;}else{camera.position.y+=2;controls.target.y+=2;}
 controls.update();paint();
};
window.addEventListener('partchange',()=>{refreshTiles();if(camera.zoom>=2.2)focus();else paint();});
new ResizeObserver(resize).observe(host);reset();resize();
