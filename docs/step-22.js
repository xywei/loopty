// Under independent links each worker offers a sorted list of completion
// times for its first, second, ... ray. Merge the lists to fill the batch.
(() => {
  const box = document.getElementById("fleet");
  function add(parent, tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    parent.append(node);
    return node;
  }
  function slider(name, value, min, max) {
    const label = add(box, "label", name);
    const output = add(label, "output", "");
    const input = add(label, "input", "");
    Object.assign(input, {type:"range", min, max, value});
    input.oninput = draw;
    return () => {
      output.value = input.value;
      return Number(input.value);
    };
  }
  const count = slider("Rays ", 120, 1, 2400);
  const delay = slider("Far round trip (ms) ", 60, 0, 300);
  const workers = ["Desktop", "Nearby", "Far"].map(name => {
    const row = add(box, "div", "");
    const bar = add(row, "progress", "");
    bar.setAttribute("aria-label", name + " share");
    const label = add(row, "span", "");
    return (rays, total) => {
      bar.max = total;
      bar.value = rays;
      label.textContent = name + " · " + (rays ? rays + " rays" : "idle");
    };
  });
  const result = add(box, "output", "");
  function draw() {
    const n = count(), latency = [0, 2, delay()];
    const perRay = [1, .5024, .137]; // milliseconds, including both transfers
    const rows = [0, 0, 0];
    let time;
    for (let k = 0; k < n; k++) {
      const ends = rows.map((r,i) => latency[i] + (r+1)*perRay[i]);
      time = Math.min(...ends);
      rows[ends.indexOf(time)]++;
    }
    workers.forEach((render, i) => render(rows[i], n));
    result.value = "Predicted completion " + time.toFixed(2) +
      " ms · Desktop alone " + n + " ms";
  }
  draw();
})();
