(() => {
  const data = JSON.parse(document.getElementById("observations").textContent);
  const box = document.querySelector("#study");
  const controls = {};
  function select(label, id, pairs) {
    const tag = document.createElement("label");
    tag.textContent = label;
    const picker = document.createElement("select");
    picker.id = id;
    for (const [key, text] of pairs) picker.add(new Option(text, key));
    tag.append(picker);
    controls[id] = picker;
    box.append(tag);
  }
  const summary = document.createElement("output");
  const chart = document.createElement("div");
  const terms = {
    native: "CPU · direct", native_factor: "CPU · product",
    gpu: "GPU · direct", gpu_factor: "GPU · product",
    numpy: "NumPy · direct", numpy_factor: "NumPy · product",
    inverse: "Precomputed cutoff", table: "Table with fallback",
    native_decide: "Direct sum and classify", evaluate_bounds: "Rate bounds per ray",
    cut_bounds: "Two cutoffs with fallback", factor_decide: "Product and classify"
  };
  const policies = {
    every: "Every tick", "adaptive-replay": "Adaptive replay",
    "adaptive-local": "Adaptive history", "batched-local": "Fixed history",
    "periodic-replay": "Fixed replay"
  };
  function spectrum() {
    const trial = data[controls.batch.value];
    const calibration = trial.cases[controls.material.value];
    const scan = calibration[controls.region.value];
    const decide = controls.contract.value === "decision";
    summary.textContent = decide ?
      scan.ambiguous.toLocaleString("en-US") + " rate-bound fallbacks · " +
      scan.table_ambiguous.toLocaleString("en-US") + " table fallbacks" :
      "Mean transmission · " + trial.rows.toLocaleString("en-US") + " depths";
    return Object.entries(scan.trials).filter(([, t]) => ("wrong" in t) === decide)
      .map(([name, t]) => ({
        name: terms[name], ns:t.median_ns,
        note:"observed range " + (Math.min(...t.samples_ns)/1000).toFixed(1) + "–" +
          (Math.max(...t.samples_ns)/1000).toFixed(1) + " µs"
      }));
  }
  function cooling() {
    const trial = data.pilot.results[controls.field.value];
    const delay = Number(controls.delay.value);
    const interval = Number(controls.interval.value);
    const sample = trial.rows.find(r => r.method === "sample" && r.interval === interval);
    summary.textContent = "First tick at target " + trial.reference + " · first scheduled check at target " + sample.first +
      " · modeled delay " + delay + " µs per decision";
    return trial.rows.filter(r => r.method === "every" || (r.method !== "sample" && r.interval === interval))
      .map(r => ({
        name: policies[r.method], ns: r.median_ns + r.checks*delay*1000,
        note: r.checks + " checks · " + r.scans + " scans · " + r.extra_ticks + " extra ticks"
      }));
  }
  const spectral = Array.isArray(data);
  if (spectral) {
    select("Output", "contract", [["map","Full map"],["decision","Pass or fail"]]);
    select("Calibration","material", [["grid","Equally spaced rates"],["jitter","Perturbed rates"],["water","Pure water"]]);
    select("Depths","region", [["uniform","Wide range"],["boundary","Near cutoff"]]);
    select("Batch","batch", [[1,"262,144"],[0,"1,024"]]);
  } else {
    select("Plate and target","field", data.pilot.results.map((r,i) =>
      [i,r.size+"² · "+(r.case === "center" ? "one patch" : "two patches")+" · "+r.threshold+"°"]));
    select("Interval cap","interval", [[16,"16 ticks"],[4,"4 ticks"],[64,"64 ticks"]]);
    select("Modeled delay per check","delay", [0,10,50,200,1000].map(d=>[d,d+" µs"]));
  }
  box.append(summary,chart);
  function render() {
    const rows = (spectral ? spectrum() : cooling()).sort((a,b)=>a.ns-b.ns);
    chart.replaceChildren();
    for (const row of rows) {
      const group = document.createElement("div");
      const value = document.createElement("strong");
      value.textContent = row.name + " · " + (row.ns/1e6).toFixed(4)+" ms";
      const bar = document.createElement("span");
      bar.style.width = 100*row.ns/rows.at(-1).ns+"%";
      group.append(value,document.createTextNode(" · "+row.note),bar);
      chart.append(group);
    }
  }
  box.addEventListener("change", render);
  render();
})();
