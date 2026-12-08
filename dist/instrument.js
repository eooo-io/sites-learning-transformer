const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
function distribution(values){const m=Math.max(...values), e=values.map(v=>Math.exp(v-m)), z=e.reduce((a,b)=>a+b);return e.map(v=>v/z)}
const palette={input:'#dfb584',attention:'#7bdacf',residual:'#d6e99b',mlp:'#a99bed',output:'#ffbb83'};
const layerColors={'Token embedding':'#e7b968','Position signal':'#ff967f','Attention norm':'#9ab6ef','Query · key · value':'#73c8ff','Causal attention':'#52dfcf','Attention residual':'#c6eb8f','Feed-forward norm':'#c0a2e8','Feed-forward network':'#ae84ff','Feed-forward residual':'#ef9ecd','Final normalization':'#e1cce8','Vocabulary readout':'#ffb57d'};
const parts=[];
function add(name,type,group,description,read){parts.push({name,type,group,description,read,color:layerColors[name]||palette[type]});}
add('Token embedding','input','INPUT','A token ID selects a learned row of eight numbers. Each tile stands for one feature of the last word.',s=>['Embedding at the final token',s.stages[0].before]);
add('Position signal','input','INPUT','A fixed pattern tells the decoder where the word occurs. Add it to the embedding to form the first hidden state.',s=>['Position signal added',s.stages[0].update]);
for(let b=0;b<2;b++){
 const group='DECODER BLOCK '+(b+1), tape=s=>s.tape[b], last=a=>a.at(-1), att=s=>s.stages[1+2*b], ffn=s=>s.stages[2+2*b];
 add('Attention norm','attention',group,'RMS normalization rescales the incoming state before the head projections. The original state also travels along a residual connection.',s=>['Normalized state',last(tape(s).normalized)]);
 add('Query · key · value','attention',group,'Three learned projections build a query to match, keys to match against, and values to mix. The eight coordinates split into two heads of four.',s=>['Query for the final token',last(tape(s).queries)]);
 add('Causal attention','attention',group,'Each head compares the current query with keys from visible positions. Its attention shares weight the value vectors. Later positions are masked.',s=>['Head 1 · attention by token',att(s).weights[0],s.tokens]);
 add('Attention residual','residual',group,'Combine both heads, project their result, and add the update to the original state. The bypass rail represents the original signal.',s=>['State after addition',att(s).after]);
 add('Feed-forward norm','mlp',group,'Rescale the updated state before it enters the feed-forward network. Each position is processed separately here.',s=>['Normalized state',last(tape(s).ffnInputs)]);
 add('Feed-forward network','mlp',group,'Expand each eight-number state into learned features. ReLU keeps positive activations, then a second projection returns to eight coordinates.',s=>['Activated features',ffn(s).features]);
 add('Feed-forward residual','residual',group,'Add the feed-forward update back to the incoming state. This is the block output handed to the next stage.',s=>['Block output',ffn(s).after]);
}
add('Final normalization','output','READOUT','Normalize the final hidden state before scoring possible next tokens.',s=>['Final normalized state',s.stages.at(-1).after]);
add('Vocabulary readout','output','READOUT','A learned projection gives each candidate a raw score. Softmax converts these logits into the next-token probabilities shown below.',s=>['Highest scoring candidates',s.top.map(r=>r.p),s.top.map(r=>r.word)]);
const get=id=>document.getElementById(id);
let selected=4, snapshot, timer=null;
const selector=get('component'), promptSelect=get('prompt');
parts.forEach((v,i)=>selector.add(new Option(v.group+' / '+v.name,i)));
['the dog near the gate','the cat near the gate','the bird in the garden','a cow by the window','the dog','the cat'].forEach(v=>promptSelect.add(new Option(v,v)));
let generatedTokens=[];
function predict(){const tokens=[...promptSelect.value.split(' '),...generatedTokens],tape=[],stages=runDecoder(tokens,decoderWeights,tape);
const top=distribution(stages.at(-1).logits).map((p,i)=>({p,word:decoderWeights.vocab[i+1]})).sort((a,b)=>b.p-a.p).slice(0,3);
snapshot={tokens,tape,stages,top};
get('sequence').textContent=tokens.join(' ');
get('restart').disabled=!generatedTokens.length;
get('candidates').textContent=top.map(({word,p})=>word+' '+(p*100).toFixed(2)+'%').join(' · ');
get('passInfo').textContent=generatedTokens.length?'Pass '+(generatedTokens.length+1)+' · “'+generatedTokens.at(-1)+'” is now input '+tokens.length+'. Earlier positions keep their states.':'Pass 1 · Draw from the full forecast to start the next pass.';
get('forecast').innerHTML=top[0].word+' <small>'+ (top[0].p*100).toFixed(2)+'%</small>';inspect(selected);}
function inspect(i){selected=i;selector.value=i;const p=parts[i];document.documentElement.style.setProperty('--accent',p.color);get('family').textContent=p.group+'  /  '+String(i+1).padStart(2,'0')+' OF '+parts.length;get('part').textContent=p.name;get('description').textContent=p.description;let [label,vals,labels]=p.read(snapshot);const max=Math.max(.00001,...vals.map(Math.abs));get('readout').innerHTML='<div class="metric">'+label+'<div class="vector" aria-hidden="true">'+vals.map(v=>'<i style="height:'+Math.max(3,Math.abs(v)/max*100)+'%;opacity:'+(v<0?.36:.9)+'"></i>').join('')+'</div><details><summary>Inspect values</summary>'+vals.map((v,j)=>(labels?.[j]||'Feature '+(j+1))+': '+v.toFixed(4)).join(' · ')+'</details></div>';get('prev').disabled=i===0;get('next').disabled=i===parts.length-1;window.dispatchEvent(new CustomEvent('partchange',{detail:i}));}
function stop(){clearInterval(timer);timer=null;get('play').textContent='Trace the forward pass';get('traceStatus').textContent='';}
function pick(i){stop();inspect(i);}
selector.onchange=()=>pick(+selector.value);get('prev').onclick=()=>pick(selected-1);get('next').onclick=()=>pick(selected+1);promptSelect.onchange=()=>{stop();generatedTokens=[];predict();};
function generateToken(){
  stop();
  const chances=distribution(snapshot.stages.at(-1).logits);
  let draw=Math.random(),i=0;
  while(i<chances.length-1 && (draw-=chances[i])>=0)i++;
  generatedTokens.push(decoderWeights.vocab[i+1]);
  window.dispatchEvent(new Event('generationstep'));
  predict();
}
get('generate').onclick=get('mapGenerate').onclick=generateToken;
get('restart').onclick=()=>{stop();generatedTokens=[];window.dispatchEvent(new Event('generationstep'));predict();};
get('play').onclick=()=>{if(timer){stop();return}inspect(0);get('play').textContent='Pause trace';get('traceStatus').textContent='Tracing '+promptSelect.value;timer=setInterval(()=>{if(selected===parts.length-1){stop();get('traceStatus').textContent='Forecast ready';}else inspect(selected+1)},1500);};
predict();

const componentRoles = [
  ['Token embedding','Looks up a learned list of eight numbers for each token, giving the decoder a representation it can calculate with.',[0]],
  ['Position signal','Adds a pattern for each place in the sentence. This gives the model information about word order.',[1]],
  ['Attention norm','Rescales each position’s numbers to a consistent overall size before attention uses them.',[2,9]],
  ['Query, key, and value','The query describes what a position is looking for. A key helps determine how well another position matches. Its value supplies the information that can be passed along.',[3,10]],
  ['Causal attention','Each head compares the query with keys at the current and earlier positions, then mixes their values according to the match. Future words are hidden.',[4,11]],
  ['Attention residual','Adds the new context from attention to the representation that entered the block. Both the earlier signal and the update travel onward.',[5,12]],
  ['Feed-forward norm','Rescales the combined representation before the next calculation. Its input now includes information from attention.',[6,13]],
  ['Feed-forward network','Works on each position separately. It expands the representation into more features, keeps positive activations, and combines them into an eight-number update.',[7,14]],
  ['Feed-forward residual','Adds that feature update back to the position’s representation. The resulting list of numbers is the block’s output.',[8,15]],
  ['Final normalization','Rescales the last block’s output before the decoder compares possible next tokens.',[16]],
  ['Vocabulary readout','Turns the final representation into one score per candidate token. Softmax converts those scores into probabilities that add up to 100%.',[17]]
];
for(const [name,role,locations] of componentRoles){
  const row=document.createElement('section');
  const title=document.createElement('h3'), description=document.createElement('p'), actions=document.createElement('div');
  title.textContent=name;description.textContent=role;
  for(const index of locations){
    const jump=document.createElement('button');
    jump.textContent=locations.length===1?'Inspect component':parts[index].group.replace('DECODER BLOCK','Block');
    jump.setAttribute('aria-label','Inspect '+name+' · '+parts[index].group);
    jump.onclick=()=>{
      pick(index);
      get('focusCam').click();
      const assembly=get('assembly');
      assembly.focus({preventScroll:true});
      assembly.scrollIntoView({block:'start'});
    };
    actions.append(jump);
  }
  row.append(title,description,actions);get('roleList').append(row);
}
