(() => {
  const box=document.querySelector("#dispatch");
  box.innerHTML=`<label>Crew size <strong></strong><input type="range" value="4" min="1" max="8"></label>
    <label>Minutes until pickup <strong></strong><input type="range" value="90" min="45" max="150"></label>
    <label>Seconds per oversize item <strong></strong><input type="range" value="120" min="30" max="180"></label>
    <output aria-live="polite"></output><div></div><a download="dispatch.csv">Download order counts and handling times (CSV)</a>`;
  const rows=[["Mon",400,100,25],["Tue",500,70,22],["Wed",600,110,45],["Thu",380,125,18],["Fri",540,130,45]];
  function render(){
    const [crew,minutes,large]=[...box.querySelectorAll("input")].map(e=>{
      e.previousElementSibling.textContent=e.value;
      return e.valueAsNumber;
    });
    const budget=crew*minutes*60;
    const hours=rows.map(([,a,b,c])=>18*a+54*b+c*large);
    const max=Math.max(...hours,budget);
    const chart=box.querySelector("div");
    chart.replaceChildren();
    hours.forEach((v,i)=>{
      const line=document.createElement("p");
      line.textContent=rows[i][0]+" · "+(v/3600).toFixed(2)+" labor hours · "+
        (v>budget?((v-budget)/60).toFixed(1)+" person-minutes short":"within capacity");
      const bar=document.createElement("span");
      bar.style.cssText="display:block;height:14px;margin-top:4px;background:linear-gradient(to right,#327d69 0 "+Math.min(budget,v)*100/max+"%,#b65526 0 "+v*100/max+"%,#edf1ec 0);position:relative";
      const tick=document.createElement("i");
      tick.style.cssText="position:absolute;top:-3px;height:20px;width:2px;background:#152c27;left:"+budget*100/max+"%";
      bar.append(tick);line.append(bar);chart.append(line);
    });
    box.querySelector("output").textContent=hours.filter(x=>x>budget).length+" of 5 waves over capacity · peak crew size ≥ "+Math.ceil(Math.max(...hours)/(60*minutes));
    box.querySelector("a").href="data:text/csv;charset=utf-8,"+encodeURIComponent([["wave","books","fragile","oversize"],["seconds",18,54,large],...rows].join("\n")+"\n");
  }
  box.addEventListener("input",render);
  render();
})();
