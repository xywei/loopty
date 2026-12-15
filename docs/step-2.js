(() => {
  const box = document.getElementById("inspection");
  box.innerHTML = `
    <style>
      #inspection {padding:clamp(12px,3vw,24px);border:1px solid var(--rule);background:white;font-size:.92rem}
      #inspection .pair {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(205px,100%),1fr));gap:1em}
      #inspection figure {margin:0;min-width:0}
      #inspection canvas {width:100%;display:block;image-rendering:pixelated}
      #inspection figcaption {padding-bottom:.4em}
      #inspection label {display:block;padding-top:.7em}
      #inspection input {display:block;width:100%;accent-color:var(--green)}
      #inspection output {display:block;padding:.5em .8em;border-left:4px solid var(--green);background:#e3efe8;margin-top:1em}
      #inspection output.review {border-color:#b73c17;background:#fff0e7;color:#78270e}
      #inspection ol {margin:.5em 0;padding-left:1.5em;max-height:8em;overflow:auto}
      #inspection code {display:block;padding:.7em;margin-top:1em}
    </style>
    <div class="pair">
      <figure><figcaption>Input · <span></span></figcaption><canvas aria-label="Raw grayscale frame"></canvas></figure>
      <figure><figcaption>Detected runs in red</figcaption><canvas aria-label="Detected runs on the frame"></canvas></figure>
    </div>
    <div class="pair">
      <label>Minimum contrast · <strong></strong> gray levels<input type="range" min="1" max="255" value="25"></label>
      <label>Minimum run length · <strong></strong> pixels<input type="range" min="1" value="12"></label>
    </div>
    <output aria-live="polite"></output><ol></ol>
    <button>Show faint scratch</button><button>Include dust</button><button>Reset sample</button>
    <details><summary>Inspect a local PGM file</summary>
      <label>8-bit P5, up to two million pixels<input type="file" accept=".pgm,image/x-portable-graymap"></label>
      <div role="alert"></div>
    </details>
    <button>Save input PGM</button><button>Save marked PNG</button>
    <code></code>`;
  const all = selector => box.querySelectorAll(selector);
  const [raw, marked] = all("canvas");
  const [contrast, length, file] = all("input");
  const [faint, dust, reset, save, png] = all("button");
  const [decision] = all("output");
  const [a, b] = all("strong");
  const [list] = all("ol");
  const ctx = marked.getContext("2d");
  let frame, pixels;

  function render() {
    const {width:w, height:h} = frame;
    const t = contrast.valueAsNumber, n = length.valueAsNumber;
    a.textContent = t;
    b.textContent = n;
    all("code")[0].textContent = "python step_2.py input.pgm --contrast " + t + " --length " + n;
    list.replaceChildren();
    ctx.putImageData(pixels, 0, 0);
    ctx.fillStyle = "#ff3723";
    let count = 0;
    const x = frame.data;
    for (let row = 1; row < h - 1; row++) {
      let start = 0;
      for (let col = 0; col <= w; col++) {
        const i = row * w + col;
        if (col < w && (x[i-w] + x[i+w])/2 - x[i] >= t) continue;
        if (col - start >= n) {
          count++;
          ctx.fillRect(start, row, col - start, 1);
          if (count <= 12) {
            const item = document.createElement("li");
            item.textContent = "Row " + row + " · columns " + start + "–" + (col-1) + " · " + (col-start) + " px";
            list.append(item);
          }
        }
        start = col + 1;
      }
    }
    decision.classList.toggle("review", count > 0);
    decision.textContent = count ? "REVIEW · " + count + (count === 1 ? " mark" : " marks") +
      (count > 12 ? " · first 12 listed" : "") : "CLEAR · no runs meet both thresholds";
  }

  function load(image) {
    frame = image;
    const {width, height, data} = frame;
    length.max = Math.max(width, 12);
    all("span")[0].textContent = width + " × " + height;
    for (const canvas of [raw, marked]) {
      canvas.width = width;
      canvas.height = height;
    }
    pixels = ctx.createImageData(width, height);
    data.forEach((v, i) => {
      const p = 4 * i;
      pixels.data[p] = pixels.data[p+1] = pixels.data[p+2] = v;
      pixels.data[p+3] = 255;
    });
    raw.getContext("2d").putImageData(pixels, 0, 0);
    render();
  }

  function sample() {
    const data = new Uint8Array(160 * 80);
    for (let i = 0; i < data.length; i++) {
      const x = i % 160, y = Math.floor(i/160);
      data[i] = 96 + Math.floor(x/3) + y + (13*x)%7;
    }
    for (const [row, lo, hi, drop] of [[17,19,109,42], [45,75,143,17], [61,39,43,65]]) {
      for (let c = lo; c < hi; c++) data[row*160+c] -= drop;
    }
    file.value = "";
    all("[role=alert]")[0].textContent = "";
    contrast.value = 25;
    length.value = 12;
    load({width:160, height:80, data});
  }

  function parse(bytes) {
    let p = 0;
    const space = x => x === 32 || (x >= 9 && x <= 13);
    function token() {
      while (space(bytes[p]) || bytes[p] === 35) {
        if (bytes[p] === 35) while (p < bytes.length && bytes[p] !== 10) p++;
        else p++;
      }
      const start = p;
      while (p < bytes.length && !space(bytes[p]) && bytes[p] !== 35) p++;
      return new TextDecoder().decode(bytes.subarray(start, p));
    }
    const magic = token(), fields = [token(), token(), token()];
    const [width, height, max] = fields.map(Number);
    if (magic !== "P5" || !fields.every(t => /^\d+$/.test(t)) || max !== 255 ||
        width < 1 || height < 3 || width * height > 2000000 || Math.max(width, height) > 8192)
      throw Error("Use an 8-bit P5 image with at least 3 rows. Limits are 8,192 pixels per side and 2 million pixels total.");
    if (bytes[p] === 13 && bytes[p+1] === 10 && bytes.length-p === 2+width*height) p++;
    if (!space(bytes[p]) || bytes.length !== p+1+width*height)
      throw Error("The pixel count differs from the PGM header.");
    return {width, height, data:bytes.subarray(p+1)};
  }

  file.onchange = async () => {
    const img = file.files[0];
    if (!img) return;
    const error = all("[role=alert]")[0];
    try {
      if (img.size > 2100000) throw Error("Files over 2.1 MB require the Python script.");
      const next = parse(new Uint8Array(await img.arrayBuffer()));
      if (img !== file.files[0]) return;
      error.textContent = "";
      load(next);
    } catch (e) {
      error.textContent = e.message + " The previous image is still displayed.";
    }
  };
  function download(name, blob) {
    const link = document.createElement("a");
    link.download = name;
    link.href = URL.createObjectURL(blob);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  save.onclick = () => download("input.pgm", new Blob(["P5\n"+frame.width+" "+frame.height+"\n255\n", frame.data]));
  png.onclick = () => marked.toBlob(blob => download("marked.png", blob));
  contrast.oninput = length.oninput = render;
  faint.onclick = () => { contrast.value = 15; length.value = 12; render(); };
  dust.onclick = () => { contrast.value = 15; length.value = 4; render(); };
  reset.onclick = sample;
  sample();
})();
