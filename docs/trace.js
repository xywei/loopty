(() => {
  const root = document.getElementById("trace");
  const traces = JSON.parse(document.getElementById("visits").textContent).traces;
  function add(parent, tag, text, cls = "") {
    const el = document.createElement(tag);
    el.textContent = text;
    el.className = cls;
    parent.append(el);
    return el;
  }
  const header = add(root, "div", "", "trace-tools");
  const label = add(header, "label", "Follow ");
  const select = add(label, "select", "");
  traces.forEach((r, i) => {
    const coords = Object.entries(r.point).map(([axis,x]) => axis+"="+x);
    select.add(new Option(r.array+" · "+coords.join(", "), i));
  });
  const back = add(header, "button", "← Back");
  const next = add(header, "button", "Next →");
  const last = add(header, "button", "Result");
  const progress = add(root, "input", "");
  progress.type = "range";
  progress.min = 0;
  progress.setAttribute("aria-label", "Schedule edit");
  const view = add(root, "div", "");
  view.setAttribute("aria-live", "polite");

  function draw(index) {
    const {steps, lifetime, array} = traces[select.value];
    const end = steps.length - 1;
    const i = Math.min(end, Math.max(0, index));
    const step = steps[i];
    const prior = steps[i-1]?.coordinates;
    back.disabled = i === 0;
    next.disabled = last.disabled = i === end;
    progress.max = end;
    progress.value = i;
    view.replaceChildren();
    add(view, "strong", (i === 0 ? "Starting point" : "Edit "+i+" of "+end));
    add(view, "code", step.edit, "trace-edit");
    add(view, "p", step.description);
    if (step.coordinates) {
      add(view, "small", "Loop order · outermost first");
      const row = add(view, "div", "", "trace-flow");
      Object.entries(step.coordinates).forEach(([axis,x], n) => {
        const changed = prior && (prior[axis] !== x || Object.keys(prior)[n] !== axis);
        const cell = add(row, "div", "", changed ? "changed" : "");
        add(cell, "span", axis);
        add(cell, "b", String(x));
        if (step.tags[axis]) add(cell, "small", step.tags[axis]);
      });
    }
    if (step.evidence.length) {
      add(view, "p", step.evidence.map(([kind,status])=>kind+" · "+status).join("   /   "), "trace-checks");
    }
    if (!lifetime || i !== end) return;
    const life = lifetime;
    add(view, "strong", "Storage slot ["+life.slot.join(", ")+"]");
    const row = add(view, "div", "", "trace-flow");
    for (const [title, point] of [["Earlier",life.previous],["Now",life.cell],["Later",life.next]]) {
      const cell = add(row, "div", "", title === "Now" ? "changed" : "");
      add(cell, "span", title);
      add(cell, "b", point ? array+"["+point.join(", ")+"]" : "—");
    }
    add(view, "p", life.writer+" writes this slot. "+(life.readers
      ? life.readers+" reader iterations, from "+life.first_read+" through "+life.last_read+"."
      : "No readers at this size."));
    if (life.next) add(view, "p", "The next write can reuse the slot after the last read.");
  }
  progress.oninput = () => draw(+progress.value);
  next.onclick = () => draw(+progress.value+1);
  back.onclick = () => draw(+progress.value-1);
  last.onclick = () => draw(Infinity);
  select.onchange = () => draw(+progress.value);
  draw(Infinity);
})();
