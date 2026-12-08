(() => {
const svgNS='http://www.w3.org/2000/svg';
const drawing=get('mapDrawing');
let mapOn=false,headIndex=0,position=null,previousPrompt='',comparison=false;
function node(tag,attrs={},text=''){
  const el=document.createElementNS(svgNS,tag);
  Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));el.textContent=text;drawing.append(el);return el;
}
function textAt(x,y,value,cls=''){return node('text',{x,y,class:cls},value);}
function box(x,y,width,height,cls){return node('rect',{x,y,width,height,class:cls});}
function line(x1,y1,x2,y2,cls){return node('line',{x1,y1,x2,y2,class:cls});}
function action(el,label,fn){
  el.setAttribute('role','button');el.setAttribute('tabindex','0');el.setAttribute('aria-label',label);
  el.onclick=fn;el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();fn();}};
}
function runPrefix(tokens){
  const tape=[],stages=runDecoder(tokens,decoderWeights,tape);
  const top=distribution(stages.at(-1).logits).map((p,i)=>({p,word:decoderWeights.vocab[i+1]})).sort((a,b)=>b.p-a.p).slice(0,3);
  return {tokens,tape,stages,top};
}
// A causal prefix has the same activations whichever tokens are appended later.
let prefixCache=[];
function prefixRuns(tokens){
 let shared=0;
 while(shared<tokens.length && prefixCache[shared]?.tokens[shared]===tokens[shared])shared++;
 prefixCache.length=shared;
 for(let i=shared;i<tokens.length;i++)prefixCache.push(runPrefix(tokens.slice(0,i+1)));
 return prefixCache;
}
function strip(x,y,values,changed=false){
  if(changed)box(x-4,y-13,84,26,'changed');
  values.forEach((v,i)=>{const cell=box(x+i*10,y-8,8,16,v<0?'negative':'positive');cell.setAttribute('opacity',.25+.75*Math.tanh(Math.abs(v)));});
}
function mapView(on){
  mapOn=on;get('mode3').setAttribute('aria-current',!on);get('mode2').setAttribute('aria-current',on);
  get('assembly').classList.toggle('mapMode',on);get('mapPane').hidden=!on;
  get('focusCam').hidden=on;document.querySelector('.viewport').hidden=on;
  inspect(selected);
}
function syncViewFromLocation(){
  const requested = location.hash === '#signal-map';
  if (requested !== mapOn) mapView(requested);
}
// Native fragment links also work in embedded browsers with restricted history APIs.
for(const [id,on] of [['mode3',false],['mode2',true]]){
  get(id).addEventListener('click',event=>{
    if(event.button===0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) mapView(on);
  });
}
window.addEventListener('hashchange',syncViewFromLocation);
window.addEventListener('pageshow',syncViewFromLocation);
get('mapToken').onchange=e=>{position=+e.target.value;inspect(selected);};
[get('head1'),get('head2')].forEach((el,i)=>el.onclick=()=>{headIndex=i;pick(selected>=9&&selected<=15?11:4);});
get('swap').onclick=()=>{
 const next=promptSelect.value.replace(/\b(dog|cat)\b/,v=>v==='dog'?'cat':'dog');
 if(next!==promptSelect.value){comparison=true;promptSelect.value=next;predict();}
};
promptSelect.addEventListener('change',()=>{comparison=false;position=snapshot.tokens.length-1;edgeSource=null;if(mapOn)renderMap();});
let edgeSource=null, appended=false;
window.addEventListener('generationstep',()=>{position=promptSelect.value.split(' ').length+generatedTokens.length-1;appended=!!generatedTokens.length;});
function renderMap(){
 if(!mapOn)return;
 const t=snapshot.tokens,n=t.length;
 if(previousPrompt!==promptSelect.value){if(!comparison||position===null||position>=n)position=n-1;previousPrompt=promptSelect.value;}
 if(position===null||position>=n)position=n-1;
 const token=get('mapToken');token.replaceChildren(...t.map((v,i)=>new Option((i+1)+' · '+v,i)));token.value=position;
 const b=selected>=9&&selected<=15?1:0, stage=parts[selected], att=selected===4||selected===11;
 const feed=selected===7||selected===14;
 const runs=prefixRuns(t),run=runs[position];
 const other=t.map((v,i)=>i===1&&v==='dog'?'cat':i===1&&v==='cat'?'dog':v);
 const comparable=['dog','cat'].includes(t[1]);
 get('swap').hidden=!comparable;get('swap').textContent='Compare with '+(t[1]==='dog'?'cat':'dog');
 const paired=comparable?runPrefix(other.slice(0,position+1)):null;
 const baseline=comparison?paired:null;
 const first=baseline?run.stages.findIndex((s,i)=>s.after.some((v,j)=>Math.abs(v-baseline.stages[i].after[j])>1e-8)):-1;
 const shares=snapshot.tape[b].allWeights[position][headIndex];
 get('head1').setAttribute('aria-pressed',headIndex===0);get('head2').setAttribute('aria-pressed',headIndex===1);
 drawing.replaceChildren();let Y=i=>93+i*48;
 const hx=att?'CAUSAL ATTENTION':feed?'FEED-FORWARD':stage.name.toUpperCase();
 for(const [x,title] of [[22,'TOKENS'],[155,'STATE IN'],[320,hx],[576,'STATE OUT'],[714,'MODEL PATH'],[933,'NEXT TOKEN']])textAt(x,35,title,'axisText');
 line(22,51,1072,51,'goldLine');node('path',{d:'M1067 46l10 5-10 5Z',class:'goldFill'});
 let valuesFor=(r)=>{
   const a=r.stages[1+b*2],f=r.stages[2+b*2], mem=r.tape[b];
   const last=arr=>arr.at(-1);
   if(selected===0)return [r.stages[0].before,r.stages[0].before];
   if(selected===1)return [r.stages[0].before,r.stages[0].after];
   if(selected>=16)return [r.stages.at(-1).before,r.stages.at(-1).after];
   switch((selected-2)%7){
    case 0:return [a.before,last(mem.normalized)];
    case 1:return [last(mem.normalized),last(mem.queries)];
    case 2:return [a.before,a.update];
    case 3:return [a.before,a.after];
    case 4:return [f.before,last(mem.ffnInputs)];
    case 5:return [last(mem.ffnInputs),f.update];
    default:return [f.before,f.after];
   }
 };
 runs.forEach((r,i)=>{
   const y=Y(i),[left,right]=valuesFor(r);
   line(104,y,155,y,'thread');line(235,y,576,y,'thread');line(655,y,706,y,'thread');
   const btn=box(20,y-16,84,32,i===position?'activeChip':'chip');action(btn,'Inspect '+t[i]+' at position '+(i+1),()=>{position=i;inspect(selected);get('mapToken').focus();});
   textAt(32,y+5,t[i],'chipText');strip(155,y,left);
   const diff=baseline&&i===position&&right.some((v,j)=>Math.abs(v-valuesFor(baseline)[1][j])>1e-8);
   strip(576,y,right,diff&&first===1&&selected===4);
 });
 if(att)shares.forEach((v,i)=>{
   const d='M235 '+Y(i)+' C365 '+Y(i)+',435 '+Y(position)+',568 '+Y(position);
   node('path',{d,class:'attentionEdge','stroke-width':1+9*v,opacity:.35+.65*v});
   const hit=node('path',{d,class:'edgeHit'});
   action(hit,'Inspect contribution from '+t[i]+' at position '+(i+1),()=>{edgeSource=i;renderMap();get('edgeSource').focus();});
 });
 else{const y=Y(position);line(235,y,568,y,'activeLine');}
 const y=Y(position);node('path',{d:'M561 '+(y-5)+'l10 5-10 5Z',class:'attentionTip'});
 box(701,62,185,Math.max(178,Y(n-1)-42),'pathFrame');
 const stack=[['Block 1',4],['Block 2',11],['Readout',17]];
 stack.forEach(([label,i],j)=>{const top=76+58*j,active=(j===0&&selected>=2&&selected<=8)||(j===1&&selected>=9&&selected<=15)||(j===2&&selected>=16);
   let el=box(708,top,168,45,active?'activeChip':'chip');action(el,'Inspect '+label,()=>pick(i));textAt(728,top+28,label,'chipText');
 });
 line(880,y,923,y,'goldLine');textAt(933,y-3,run.top[0].word,'prediction');textAt(934,y+22,(100*run.top[0].p).toFixed(2)+'%','forecastPct');
 if(generatedTokens.length){
   const bottom=Y(n-1)+48;
   const path='M1024 '+(Y(n-2)+22)+' V'+bottom+' H62 V'+(Y(n-1)+20);
   node('path',{d:path,class:'returnEdge'});
   node('path',{d:'M56 '+(Y(n-1)+26)+'l6 -9 6 9Z',class:'goldFill'});
   textAt(245,bottom-5,'PREVIOUS DRAW  /  '+generatedTokens.at(-1),'axisText');
   if(appended&&!matchMedia('(prefers-reduced-motion: reduce)').matches){
     const dot=node('circle',{r:5,class:'goldFill'});
     const motion=document.createElementNS(svgNS,'animateMotion');
     motion.setAttribute('path',path);motion.setAttribute('dur','0.9s');motion.setAttribute('begin','indefinite');motion.setAttribute('fill','freeze');dot.append(motion);motion.beginElement?.();
   }
   appended=false;
 }
 drawing.setAttribute('viewBox','0 0 1100 '+Math.max(260,Y(n-1)+(generatedTokens.length?66:42)));
 updateEdgeInspector(att,b,shares,t);
 updatePairedForecast(paired,run,t,position);
 get('mapKey').textContent=(att?'Line width = attention share. Output = projected mixture.':feed?'Each row transforms one position independently.':selected===17?'Strips show the readout input before and after normalization.':'Strips show the selected operation’s feature values.')+'  Teal = positive · violet = negative.';
 get('mapCompare').textContent=baseline?(first<0?'Both runs still match at this position.':'First difference at “'+t[position]+'”: '+(['input representation','Block 1 attention','Block 1 feed-forward','Block 2 attention','Block 2 feed-forward','final normalization'][first])+'. Previous forecast: '+baseline.top[0].word+' '+(baseline.top[0].p*100).toFixed(2)+'%.'):'';
 get('family').textContent=stage.group+' / POSITION '+(position+1)+' · '+t[position];
 let [label,vals,labels]=stage.read(run);
 if(att){label='Head '+(headIndex+1)+' · share by source token';vals=shares;labels=t.slice(0,position+1);}
 get('readout').innerHTML='<div class="metric">'+label+'</div>';
 if(att){vals.forEach((v,i)=>{const row=document.createElement('div');row.className='shareRow';row.innerHTML='<span>'+labels[i]+' · '+(i+1)+'</span><meter min="0" max="1" value="'+v+'"></meter><span>'+(v*100).toFixed(1)+'%</span>';get('readout').append(row);});}
 else{const el=document.createElement('details');el.innerHTML='<summary>Inspect values</summary>'+vals.map((v,j)=>(labels?.[j]||'Feature '+(j+1))+': '+v.toFixed(4)).join(' · ');get('readout').append(el);}
}
function updateEdgeInspector(active,b,shares,tokens){
 const panel=get('edgeDetail');panel.hidden=!active;
 if(!active)return;
 if(edgeSource===null||edgeSource>=shares.length)edgeSource=shares.indexOf(Math.max(...shares));
 const i=edgeSource,share=shares[i],values=snapshot.tape[b].values[i].slice(headIndex*4,headIndex*4+4);
 panel.innerHTML='<h3>Inside an attention connection</h3><label>Source token <select id="edgeSource"></select></label><p>Block '+(b+1)+', head '+(headIndex+1)+' · '+tokens[i]+' → '+tokens[position]+' · share '+(100*share).toFixed(2)+'%</p><table><thead><tr><th>Head coordinate</th><th>Value</th><th>Share × value</th></tr></thead><tbody>'+
 values.map((v,j)=>'<tr><th>'+(j+1)+'</th><td>'+v.toFixed(5)+'</td><td>'+(share*v).toFixed(5)+'</td></tr>').join('')+'</tbody></table><p>The head sums these weighted vectors across source positions. Other heads and later operations also contribute to the forecast.</p>';
 const select=get('edgeSource');shares.forEach((_,j)=>select.add(new Option((j+1)+' · '+tokens[j],j)));select.value=i;
 select.onchange=()=>{edgeSource=Number(select.value);renderMap();get('edgeSource').focus();};
}
function updatePairedForecast(paired,run,tokens,pos){
 const panel=get('pairedForecast');panel.hidden=!paired;
 if(!paired)return;
 const [dog,cat]=tokens[1]==='dog'?[run,paired]:[paired,run];
 const probabilities=[dog,cat].map(r=>distribution(r.stages.at(-1).logits));
 panel.innerHTML='<h3>Same weights, two forecasts</h3><p>Next-token probabilities at position '+(pos+1)+'. Only the animal in the starting sentence changes; both runs use the same generated suffix.</p><table><thead><tr><th>Candidate</th><th>Dog input</th><th>Cat input</th></tr></thead><tbody>'+
 ['barks','purrs'].map(w=>{const i=decoderWeights.vocab.indexOf(w)-1;return '<tr><th>'+w+'</th>'+probabilities.map(p=>'<td>'+(p[i]*100).toFixed(3)+'%</td>').join('')+'</tr>';}).join('')+'</tbody></table>';
}
window.addEventListener('partchange',renderMap);

if(location.hash==='#signal-map')mapView(true);

})();
