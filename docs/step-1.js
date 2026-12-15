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

// Track values that still have a reader, independent of storage allocation.
(() => {
  const panel = document.getElementById("row-order");
  panel.innerHTML = `
    <label>Schedule
      <select><option>Original</option><option>Fused</option><option>Substituted</option></select>
    </label>
    <label>Completed row actions <input type="range" min="0" max="10" value="5"></label>
    <div class="row-order"></div>
    <output aria-live="polite"></output>`;
  const mode = panel.querySelector("select");
  const tick = panel.querySelector("input");
  const grid = panel.querySelector(".row-order");
  const days = ["Mon", "Tue", "Wed", "Thu", "Fri"];
  function draw() {
    const version = mode.selectedIndex;
    tick.max = version === 2 ? 5 : 10;
    const t = tick.valueAsNumber;
    const produced = [Math.min(t,5), Math.ceil(t/2), t][version];
    const consumed = [Math.max(0,t-5), Math.floor(t/2), t][version];
    grid.replaceChildren();
    for (const label of ["", "Products still needed", "Total"]) {
      const header = document.createElement("b");
      header.textContent = label;
      grid.append(header);
    }
    days.forEach((day,i) => {
      const name = document.createElement("span");
      name.textContent = day;
      const row = document.createElement("span");
      const live = i < produced && i >= consumed;
      row.textContent = version === 2 ? "Inline" : live ? "3 products" : i < consumed ? "Consumed" : "Pending";
      row.classList.toggle("live", live);
      const total = document.createElement("span");
      total.textContent = i < consumed ? "Ready" : "Pending";
      total.classList.toggle("done", i < consumed);
      grid.append(name, row, total);
    });
    panel.querySelector("output").textContent =
      `Action ${t} of ${tick.max} · ${3*(produced-consumed)} intermediate values still needed · ${consumed} of 5 totals ready`;
  }
  panel.addEventListener("input",draw);
  draw();
})();
