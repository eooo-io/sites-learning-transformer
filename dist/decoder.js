// Each row represents one visible token. Earlier positions are recomputed at
// every block so the second block can attend to their contextual representations.
function project(row, matrix) {
  return matrix[0].map((_,j)=>row.reduce((sum,x,i)=>sum+x*matrix[i][j],0));
}
function rms(row) {
  const scale=Math.sqrt(row.reduce((s,x)=>s+x*x,0)/row.length+1e-5);
  return row.map(x=>x/scale);
}
function sumRows(a,b) {return a.map((x,i)=>x+b[i])}
function runDecoder(tokens, m=decoderWeights, tape=null) {
  const last=tokens.length-1;
  const positions=tokens.map((_,i)=>Array.from({length:8},(_,j)=>{
    const angle=i/10000**(2*Math.floor(j/2)/8);
    return .25*(j%2?Math.cos(angle):Math.sin(angle));
  }));
  const embeddings=tokens.map(t=>m.embed[Math.max(0,m.vocab.indexOf(t))]);
  let rows=embeddings.map((v,i)=>sumRows(v,positions[i]));
  const stages=[{kind:'input',before:embeddings[last],update:positions[last],after:rows[last]}];
  for(let block=0;block<2;block++){
    const normalized=rows.map(rms);
    const [queries,keys,values]=['q','k','v'].map(k=>normalized.map(x=>project(x,m[block+k])));
    const incoming=rows;
    const allWeights=[], contexts=[];
    let focusWeights;
    const attention=queries.map((query,i)=>{
      const context=[], weights=[];
      for(let h=0;h<2;h++){
        const start=h*4;
        const scores=keys.slice(0,i+1).map(k=>dot(query.slice(start,start+4),k.slice(start,start+4))/2);
        const w=distribution(scores);
        weights.push(w);
        for(let d=start;d<start+4;d++)context.push(w.reduce((s,v,j)=>s+v*values[j][d],0));
      }
      if(tape){allWeights.push(weights);contexts.push(context)}
      if(i===last)focusWeights=weights;
      return project(context,m[block+'o']);
    });
    const attended=rows.map((x,i)=>sumRows(x,attention[i]));
    stages.push({kind:'attention',block,before:rows[last],update:attention[last],after:attended[last],weights:focusWeights});
    const ffnInputs=attended.map(rms);
    const features=ffnInputs.map(x=>project(x,m[block+'up']).map(v=>Math.max(0,v)));
    if(tape)tape.push({incoming,normalized,queries,keys,values,allWeights,contexts,attended,ffnInputs,features});
    const updates=features.map(x=>project(x,m[block+'down']));
    rows=attended.map((x,i)=>sumRows(x,updates[i]));
    stages.push({kind:'ffn',block,before:attended[last],update:updates[last],after:rows[last],features:features[last]});
  }
  const final=rms(rows[last]),logits=project(final,m.readout);
  stages.push({kind:'output',before:rows[last],after:final,logits});
  return stages;
}
