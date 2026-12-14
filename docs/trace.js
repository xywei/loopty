(() => {
  const root = document.getElementById("trace");
  const {traces, timelines, implementation} =
    JSON.parse(document.getElementById("visits").textContent);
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
  for (const {title} of timelines) {
    select.add(new Option("Execution · "+title, select.options.length));
  }
  if (timelines.length) {
    const jump = add(root, "div", "", "trace-switch");
    for (const [i,timeline] of timelines.entries()) {
      const b = add(jump, "button", timeline.title);
      b.onclick = () => {
        select.value = traces.length+i;
        select.onchange();
        inspector.open = true;
      };
    }
  }
  const back = add(header, "button", "← Back");
  const next = add(header, "button", "Next →");
  const last = add(header, "button", "Result");
  const progress = add(root, "input", "");
  progress.type = "range";
  progress.min = 0;
  progress.setAttribute("aria-label", "Schedule edit");
  const view = add(root, "div", "");
  view.setAttribute("aria-live", "polite");

  const inspector = add(root, "details", "", "trace-how");
  add(inspector, "summary", "Inspect values, execution and evidence");
  add(inspector, "div", "").id = "portable";
  let active;
  function inspect() {
    if (inspector.open && active) {
      root.dispatchEvent(new CustomEvent('inspect-event', {detail: active}));
    }
  }
  inspector.ontoggle = inspect;

  function action(timeline, i) {
    const {steps, progress} = timeline;
    const {event, needs, held} = steps[i];
    active = {graph:timeline.graph, event:event.name};
    inspect();
    add(view, "strong", "Event "+(i+1)+" of "+steps.length+" · worker "+event.agent);
    add(view, "code", event.name, "trace-edit");
    const row = add(view, "div", "", "trace-flow");
    for (const [label, values] of [["Needs",needs],["Completes",event.completes],
         ["Reads",event.reads],["Writes",event.writes]]) {
      if (!values.length) continue;
      const col = add(row, "div", "", label==="Completes" ? "changed" : "");
      add(col, "small", label);
      add(col, "span", values.join(", "));
    }
    add(view, "strong", held.length ? "Buffers still in use" : "No outstanding requests");
    for (const b of held) {
      const access = [];
      if (b.reads.length) access.push("reading "+b.reads.join(", "));
      if (b.writes.length) access.push("writing "+b.writes.join(", "));
      const peer = b.peer ? " · paired with "+b.peer : "";
      add(view, "p", b.issue+peer+" · "+(access.join(" and ") || "pending"), "trace-loan");
    }
    const states = progress.states===null ? "Checked prerequisite graph." :
      "Checked "+progress.states+" reachable states.";
    add(view, "p", states+" Showing one permitted order.", "trace-checks");
  }

  function draw(index) {
    const timeline = timelines[+select.value-traces.length];
    const {steps, lifetime, array} = timeline || traces[select.value];
    const end = steps.length - 1;
    const i = Math.min(end, Math.max(0, index));
    const step = steps[i];
    const prior = steps[i-1]?.coordinates;
    back.disabled = i === 0;
    next.disabled = last.disabled = i === end;
    progress.max = end;
    progress.value = i;
    view.replaceChildren();
    progress.setAttribute("aria-label", timeline ? "Execution event" : "Schedule edit");
    inspector.hidden = !timeline;
    if (timeline) return action(timeline, i);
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
  let followingEvents = false;
  select.onchange = () => {
    const wasTimeline = followingEvents;
    followingEvents = +select.value >= traces.length;
    draw(followingEvents ? 0 : wasTimeline ? Infinity : +progress.value);
  };
  if (Object.keys(implementation).length) {
    const details = add(root, "details", "", "trace-how");
    add(details, "summary", "How the implementation uses this schedule");
    for (const [key, value] of Object.entries(implementation)) {
      add(details, "strong", key);
      add(details, "p", value);
    }
  }
  if (timelines.length && traces.every(r => r.steps.length === 1)) {
    select.value = traces.length;
    select.onchange();
  } else {
    draw(Infinity);
  }
})();
