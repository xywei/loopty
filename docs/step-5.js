(() => {
  const box = document.querySelector("#listen");
  box.innerHTML = `<audio controls preload="metadata"></audio>
    <label>Minimum correlation <strong></strong><input type="range" min="8" max="100" value="80"></label>
    <canvas width="900" height="210" aria-label="Positive correlations over three seconds, with the threshold in orange and accepted peaks in dark green"></canvas>
    <output aria-live="polite"></output>
    <a download="line.wav">Recording WAV</a> · <a download="click.wav">Template WAV</a>`;
  const rate = 8000, size = 240, data = new Int16Array(rate * 3), clip = new Int16Array(size);
  let seed = 87;
  for(let i=0;i<data.length;i++) {
    seed = (1664525*seed+1013904223) >>> 0;
    data[i] = Math.round(3000 * seed / 4294967296 - 1500);
  }
  for(let i=0;i<size;i++) {
    const t=i/rate;
    clip[i]=Math.round(12000 * Math.sin(Math.PI*i/(size-1))**2 * Math.sin(2*Math.PI*(500*t+26000*t*t)));
    [2400,8170,18560].forEach((a,j)=>data[a+i]+=Math.round(clip[i]*[.9,.25,.6][j]));
  }
  function wav(x) {
    const bytes = new DataView(new ArrayBuffer(44+x.byteLength));
    const label=(i,s)=>[...s].forEach((c,j)=>bytes.setUint8(i+j,c.charCodeAt(0)));
    const u=(i,n)=>bytes.setUint32(i,n,true);
    label(0,"RIFF"); u(4,36+x.byteLength); label(8,"WAVEfmt "); u(16,16);
    u(20,65537); u(24,rate); u(28,2*rate); u(32,16*65536+2);
    label(36,"data"); u(40,x.byteLength);
    x.forEach((v,i)=>bytes.setInt16(44+2*i,v,true));
    return URL.createObjectURL(new Blob([bytes.buffer],{type:"audio/wav"}));
  }
  const links=box.querySelectorAll("a");
  box.querySelector("audio").src=links[0].href=wav(data);
  links[1].href=wav(clip);
  const average=clip.reduce((a,b)=>a+b,0)/size;
  const centered=Float64Array.from(clip,v=>v-average);
  const energy=centered.reduce((a,b)=>a+b*b,0);
  const scores=Array.from({length:data.length-size+1},(_,i)=>{
    let sum=0,squares=0,product=0;
    for(let j=0;j<size;j++){
      const v=data[i+j];
      sum+=v; squares+=v*v; product+=v*centered[j];
    }
    return product/Math.sqrt(energy*(squares-sum*sum/size));
  });
  const order=scores.map((_,i)=>i).sort((a,b)=>scores[b]-scores[a]);
  const slider=box.querySelector("input"), ctx=box.querySelector("canvas").getContext("2d");
  function render(){
    const threshold=slider.valueAsNumber/100;
    box.querySelector("strong").textContent=threshold.toFixed(2);
    const hits=[];
    for(const i of order){
      if(scores[i]<threshold) break;
      if(!hits.some(j=>Math.abs(i-j)<rate/10)) hits.push(i);
    }
    hits.sort((a,b)=>a-b);
    ctx.clearRect(0,0,900,210);
    ctx.fillStyle="#97bdb4";
    scores.forEach((v,i)=>ctx.fillRect(i*900/data.length,178,1,-Math.max(0,v)*168));
    ctx.fillStyle="#993d16";
    ctx.fillRect(0,178-168*threshold,900,3);
    ctx.fillStyle="#005449";
    hits.forEach(i=>ctx.fillRect(i*900/data.length-3,178,6,-scores[i]*168));
    ctx.font="20px system-ui";
    for(let i=0;i<3;i++)ctx.fillText(i+" s",i*300+2,204);
    box.querySelector("output").textContent=hits.length?
      hits.length+(hits.length===1?" detected match · ":" detected matches · ")+hits.map(i=>(i/rate).toFixed(3)+" s").join(", "):"No matches";
  }
  slider.addEventListener("input",render);
  render();
})();
