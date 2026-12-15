(() => {
  const root = document.getElementById("plate");
  if (!root) return;
  const rows = 17, cols = 29, limit = 200;
  const frames = [new Float64Array(rows * cols)];
  for (let i = 7; i <= 9; i++)
    for (let j = 13; j <= 15; j++) frames[0][i * cols + j] = 80;
  for (let t = 1; t <= limit; t++) {
    const a = frames[t - 1], b = new Float64Array(a.length);
    for (let i = 1; i < rows - 1; i++) {
      for (let j = 1; j < cols - 1; j++) {
        const k = i * cols + j;
        b[k] = (a[k] + ((a[k-cols]+a[k+cols])/2 + (a[k-1]+a[k+1])/2)/2)/2;
      }
    }
    frames.push(b);
  }
  const peak = frames.map(a => Math.max(...a));
  root.innerHTML = `
    <style>
      #plate { border:1px solid #71859866; border-radius:14px; padding:1em; margin:1.5em 0; font-variant-numeric:tabular-nums }
      #plate .pair { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,235px),1fr)); gap:1.4em; align-items:center }
      #plate label,#plate output { display:block; font-size:.92em }
      #plate label { margin-top:.6em }
      #plate strong { float:right }
      #plate input { width:100%; accent-color:#138477; margin: .55em 0 }
      #plate canvas { display:block; width:100%; border-radius:6px }
      #plate button { font:inherit; color:inherit; background:none; border:1px solid #718598aa; border-radius:6px; padding:.28em .65em; cursor:pointer }
      #plate button:hover { background:#13847720 }
      #plate .legend { display:flex; align-items:center; gap:.65em; font-size:.85em }
      #plate .legend span { flex:1; height:.55em; background:linear-gradient(to right,#122942,#168c98,#f4c45c,#ff745a) }
      #plate output { margin:.9em 0 }
    </style>
    <div class="pair">
      <div>
        <canvas width="580" height="340" role="img" aria-label="Plate temperature with a dashed line between the two workers"></canvas>
        <div class="legend">Bath<span></span>+80°</div>
      </div>
      <div>
        <label>Tick <strong></strong><input type="range" min="0" max="200" value="10"></label>
        <label>Target above bath <strong></strong><input type="range" min="1" max="80" value="12"></label>
        <output aria-live="polite"></output>
        <button type="button">Return to tick 0</button> <button type="button">First tick at target</button>
      </div>
    </div>`;
  const [time, target] = root.querySelectorAll("input");
  const [tickLabel, goalLabel] = root.querySelectorAll("strong");
  const [start, jump] = root.querySelectorAll("button");
  const ctx = root.querySelector("canvas").getContext("2d");
  const colors = [[18,41,66], [22,140,152], [244,196,92], [255,116,90]];
  function paint() {
    const tick = time.valueAsNumber, goal = target.valueAsNumber;
    const first = peak.findIndex(t => t <= goal);
    tickLabel.textContent = tick;
    goalLabel.textContent = "+" + goal + "°";
    target.setAttribute("aria-valuetext", goal + " degrees above bath");
    const field = frames[tick];
    let above = 0;
    field.forEach((v, k) => {
      const x = (k % cols)*20, y = Math.floor(k/cols)*20;
      const u = 3*v/80, c = Math.min(Math.floor(u), 2);
      const rgb = colors[c].map((a,i) => Math.round(a+(colors[c+1][i]-a)*(u-c)));
      ctx.fillStyle = "rgb(" + rgb.join(",") + ")";
      ctx.fillRect(x, y, 20, 20);
      if (v > goal) {
        above++;
        ctx.fillStyle = "#fff";
        ctx.fillRect(x+7, y+7, 6, 6);
      }
    });
    ctx.setLineDash([8, 6]);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, 180);
    ctx.lineTo(580, 180);
    ctx.stroke();
    root.querySelector("output").textContent =
      "Peak temperature +" + peak[tick].toFixed(2) + "° above bath · " +
      above + (above === 1 ? " cell" : " cells") + " above target. " +
      (first < 0 ? "Peak exceeds target at tick 200." : "All cells first meet the target at tick " + first + ".");
    jump.disabled = first < 0;
    jump.onclick = () => { time.value = first; paint(); };
  }
  start.onclick = () => { time.value = 0; paint(); };
  time.oninput = target.oninput = paint;
  paint();
})();
