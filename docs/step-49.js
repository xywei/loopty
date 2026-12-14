(() => {
  const trials = JSON.parse(document.getElementById("meter").textContent).measured.trials;
  const lab = document.getElementById("meter-lab");
  lab.innerHTML = `<label>Warm calls <select id="calls"><option>1</option><option>10</option><option>100</option><option>1000</option></select></label>
    <label>Minimum <select id="minimum"><option value="0">Continuous</option><option value="1">1 second</option><option value="60">1 minute</option></select></label>
    <label>Deadline <select id="limit"><option value="200">200 ms</option><option value="1">1 ms</option><option value="1000">1 second</option><option value="60000">1 minute</option></select></label>
    <output aria-live="polite"></output><div></div>`;
  const names = ["CPU · 64", "CPU · 16", "GPU · 64", "GPU · 16", "GPU · 16, group 128", "Shared · 16"];
  function render() {
    const [calls, floor, limit] = [...lab.querySelectorAll("select")].map(x => Number(x.value));
    const rows = Object.values(trials).map(({median_ns, hourly}, i) => {
      const ns = median_ns * calls;
      const price = Math.ceil(Math.max(ns, floor * 1e9) / 3.6e12 * hourly);
      return {name:names[i], ns, price, fits:ns <= limit * 1e6};
    });
    const winner = rows.filter(x => x.fits).sort((a,b) => a.price-b.price || a.ns-b.ns)[0];
    lab.querySelector("output").textContent = winner ?
      "Lowest estimated bill · " + winner.name + " · $" + (winner.price / 1e9).toFixed(9) :
      "No measured median meets this deadline.";
    const chart = lab.querySelector("div");
    chart.replaceChildren();
    const max = Math.max(...rows.map(x => x.price));
    for (const row of rows) {
      const line = document.createElement("div");
      line.textContent = row.name + " · " + (row.ns / 1e6).toFixed(2) + " ms · " +
        row.price.toLocaleString("en-US") + " nano-USD" + (row.fits ? "" : " · late");
      const bar = document.createElement("span");
      bar.style.width = (100 * row.price / max) + "%";
      bar.style.background = row === winner ? "#006557" : row.fits ? "#78a99e" : "#ae7955";
      line.append(bar);
      chart.append(line);
    }
  }
  lab.addEventListener("change", render);
  render();
})();
