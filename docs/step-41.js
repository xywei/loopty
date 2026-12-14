(() => {
  const rows = JSON.parse(document.getElementById("visits").textContent).scenarios;
  const box = document.getElementById("rental");
  box.innerHTML = `<label for="deadline">Time allowed <strong></strong></label>
    <input type="range" id="deadline" min="0" step="1">
    <output for="deadline" aria-live="polite"></output>
    <meter min="0" max="1" aria-label="Fraction of deadline used"></meter>`;
  const slider = box.querySelector("input");
  const meter = box.querySelector("meter");
  slider.max = rows.length - 1;
  slider.value = rows.findIndex(row => row.deadline === 600);
  function render() {
    const row = rows[slider.valueAsNumber];
    const label = row.deadline + " seconds";
    box.querySelector("strong").textContent = label;
    slider.setAttribute("aria-valuetext", label);
    meter.hidden = !row.instances;
    let text = "No available combination meets this deadline.";
    if (row.instances) {
      const mix = Object.entries(row.instances).map(([name, count]) =>
        count + " × " + name.replace(/^1x /, "")).join(" + ");
      meter.value = row.seconds / row.deadline;
      text = "$" + (row.micro_usd / 1e6).toFixed(3) + " · " + mix +
        " · " + row.seconds + " s elapsed · " + (row.deadline - row.seconds) + " s spare";
    }
    box.querySelector("output").textContent = text;
  }
  slider.addEventListener("input", render);
  render();
})();
