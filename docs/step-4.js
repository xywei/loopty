(() => {
  const panel = document.getElementById("spectrometer");
  panel.innerHTML = `
    <div class="sp-head">
      <div><small>Mean transmission across 16 bands</small><output aria-live="polite"></output></div>
      <div class="sp-pass"></div>
    </div>
    <div class="sp-bars" role="img"></div>
    <div class="sp-scale"><span>Band 1 · least absorbed</span><span>Band 16 · most absorbed</span></div>
    <div class="sp-controls">
      <label>Thickness <b></b><input type="range" min="0" max="8" step="0.01" value="1"></label>
      <label>Absorption strength <b></b><input type="range" min="0.25" max="2" step="0.05" value="1"></label>
    </div>
    <button type="button">Find minimum thickness for transmission below 50%</button>
    <button type="button">Reset</button>
    <p></p>
    <div class="sp-files">Download inputs <a download="depths.csv">Depths CSV</a>
      <a download="calibration.csv">Calibration CSV</a></div>`;
  const [depth, strength] = panel.querySelectorAll("input");
  const [mm, factor] = panel.querySelectorAll("b");
  const [sample, calibration] = panel.querySelectorAll("a");
  const plot = panel.querySelector(".sp-bars");
  const bars = Array.from({length:16}, () => {
    const bar = document.createElement("span");
    plot.append(bar);
    return bar;
  });
  const rates = () => bars.map((_, i) => (i+1) / 16 * strength.valueAsNumber);
  const bands = x => rates().map(rate => Math.exp(-x * rate));
  const mean = values => values.reduce((a,b) => a+b,0) / values.length;
  const percent = value => (100*value).toFixed(2) + "%";
  const csv = (name, values) => "data:text/csv;charset=utf-8," +
    encodeURIComponent([name, ...values, ""].join("\n"));
  function draw() {
    const x = depth.valueAsNumber;
    const values = bands(x);
    const answer = mean(values);
    mm.textContent = x.toFixed(2) + " mm";
    factor.textContent = strength.valueAsNumber.toFixed(2) + "×";
    depth.setAttribute("aria-valuetext", mm.textContent);
    strength.setAttribute("aria-valuetext", factor.textContent);
    panel.querySelector("output").textContent = percent(answer);
    panel.querySelector(".sp-pass").textContent = answer < 0.5 ?
      "Below the 50% limit" : "At or above the 50% limit";
    plot.setAttribute("aria-label", "Transmission per band, from " +
      percent(values[0]) + " down to " + percent(values[15]));
    bars.forEach((bar, i) => {
      bar.style.height = (100*values[i]) + "%";
      bar.title = "Band " + (i+1) + " · " + percent(values[i]);
    });
    // Isolate the effect of rounding each contribution and running sum.
    const f = Math.fround;
    const single = values.reduce((a,b) => f(a+f(b)),0) / 16;
    panel.querySelector("p").textContent = "Rounding each band and each addition to float32 changes mean transmission by " +
      Math.abs(single-answer).toExponential(2) + " (absolute difference on a 0 to 1 scale).";
    sample.href = csv("depth_mm", [0,x,2*x]);
    calibration.href = csv("rate_per_mm", rates());
  }
  const [solve, reset] = panel.querySelectorAll("button");
  solve.onclick = () => {
    // Evaluate the same hundredths of a millimetre that the slider offers.
    for (let i=1; i<=800; i++) {
      if (mean(bands(i/100)) < 0.5) {
        depth.value = i/100;
        break;
      }
    }
    draw();
  };
  reset.onclick = () => {
    depth.value = strength.value = "1";
    draw();
  };
  panel.addEventListener("input",draw);
  draw();
})();

(() => {
  const map = document.getElementById("ray-map");
  map.innerHTML = `<label>Samples <strong></strong>
    <input type="range" min="1" max="128" value="65"></label>
    <label>Group width <select><option>16</option><option>32</option><option selected>64</option></select></label>
    <div></div><output aria-live="polite"></output>`;
  const count = map.querySelector("input");
  const width = map.querySelector("select");
  const grid = map.querySelector("div");
  function draw() {
    const n = count.valueAsNumber, w = Number(width.value);
    const groups = Math.ceil(n / w);
    map.querySelector("strong").textContent = n;
    grid.replaceChildren();
    for (let g = 0; g < groups; g++) {
      const row = document.createElement("div");
      const active = Math.min(n - g*w, w);
      row.textContent = `Group ${g} · samples ${g*w}–${g*w+active-1}`;
      const strip = document.createElement("div");
      strip.style.gridTemplateColumns = `repeat(${w}, 1fr)`;
      for (let item = 0; item < w; item++) {
        const cell = document.createElement("i");
        cell.classList.toggle("active", item < active);
        strip.append(cell);
      }
      row.append(strip);
      grid.append(row);
    }
    map.querySelector("output").textContent =
      `${n} active · ${w*groups-n} skipped · last sample at group ${groups-1}, item ${(n-1)%w}`;
  }
  map.addEventListener("input", draw);
  draw();
})();
