(() => {
  const panel = document.getElementById("cosine-filter");
  panel.innerHTML = `
    <label>Modes per axis <strong></strong>
      <input type="range" min="1" max="32" value="4">
    </label>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:4%">
      <div>Input<canvas width="320" height="320" aria-label="32 by 32 image with vertical stripes"></canvas></div>
      <div>Reconstruction<canvas width="320" height="320"></canvas></div>
    </div>
    <output aria-live="polite"></output>
    <code></code>`;
  const slider = panel.querySelector("input");
  const [source, result] = panel.querySelectorAll("canvas");
  const wave = (x, frequency) => Math.cos(Math.PI * (x + .5) * frequency / 32);

  // In this synthetic field every mode is known. Projecting onto the first
  // m rows and columns retains exactly the terms whose frequencies are < m.
  function value(y, x, m) {
    return 50 + (m > 1 ? 8 * wave(y, 1) : 0)
      + (m > 2 ? 4 * wave(x, 2) : 0)
      + (m > 23 ? 3 * wave(x, 23) : 0);
  }

  function paint(canvas, m) {
    const ctx = canvas.getContext("2d");
    let squared = 0;
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        const v = value(y, x, m);
        squared += (v - value(y, x, 32)) ** 2;
        // The same 35–65 scale applies to both images.
        const t = (v - 35) / 30;
        ctx.fillStyle = `rgb(${10+237*t},${75+171*t},${74+127*t})`;
        ctx.fillRect(x*10, y*10, 10, 10);
      }
    }
    return Math.sqrt(squared/1024);
  }

  function update() {
    const m = slider.valueAsNumber;
    const rms = paint(result, m);
    const description = m === 1 ? "Constant field" : m === 2 ? "Vertical gradient"
      : m < 24 ? "Smooth background" : "Stripes retained";
    result.setAttribute("aria-label", description);
    panel.querySelector("strong").textContent = m;
    panel.querySelector("output").textContent =
      `${description} · ${m*m} of 1,024 coefficients · RMS change ${rms.toFixed(3)}`;
    panel.querySelector("code").textContent = `python step_6.py --keep ${m}`;
  }
  paint(source, 32);
  slider.addEventListener("input", update);
  update();
})();
