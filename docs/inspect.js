const report = document.querySelector('#report');
const error = document.querySelector('#error');
const operations = new Set(document.currentScript?.dataset.operations?.split(' '));

function add(parent, tag, text = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

// Group equal display histories only. Evidence belongs to individual recipes.
function branch(parent, step) {
  if (parent.steps.has(step)) return parent.steps.get(step);
  const details = add(add(parent.list, 'li'), 'details');
  details.open = true;
  add(add(details, 'summary'), 'code', step);
  const child = {list: add(details, 'ul'), steps: new Map()};
  parent.steps.set(step, child);
  return child;
}

function launches(parent, calls) {
  add(parent, 'strong', 'Static launch order');
  for (const [i, call] of calls.entries()) {
    const block = add(parent, 'details');
    block.open = true;
    const barriers = call.events.filter(e => e.kind === 'barrier').length;
    add(block, 'summary', (i + 1) + ' · ' + call.name + ' · barriers ' + barriers);
    const list = add(block, 'ol');
    let depth = 0;
    for (const event of call.events) {
      if (event.kind === 'leave') depth--;
      const row = add(list, 'li');
      row.style.paddingLeft = Math.min(8, depth) * 0.75 + 'em';
      add(row, 'code', event.kind + ' ' + event.name);
      if (event.kind === 'enter') depth++;
      if (event.kind === 'barrier') {
        row.className = 'boundary';
        if (event.memory) row.append(' · memory ' + event.memory);
      }
    }
  }
}

function execution(parent, data) {
  const conflict = data.witness;
  if (typeof data.ok !== 'boolean' || data.ok !== (conflict === null)
      || (!data.ok && (typeof conflict?.before !== 'string' || typeof conflict.reason !== 'string'))
      || (data.reference !== undefined && !Array.isArray(data.reference))
      || !Array.isArray(data.syncs)
      || !data.events.every(e => Array.isArray(e.reads) && Array.isArray(e.writes)
          && Array.isArray(e.completes))
      || !data.syncs.every(s => Array.isArray(s.participants) && (s.endpoints == null || Array.isArray(s.endpoints))
          && (s.resources === null || Array.isArray(s.resources)))) throw Error('Invalid execution');
  add(parent, 'strong', data.ok ? 'Reported result · ordering check passed' : 'Reported result · ordering conflict');
  if (data.reference) add(parent, 'p', 'Reference order · ' + data.reference.join(' → '));
  if (conflict) {
    const edge = [conflict.before, conflict.after].filter(Boolean).join(' → ');
    add(parent, 'p', [edge, conflict.resource, conflict.reason].filter(Boolean).join(' · ')).className = 'conflict';
  }
  add(parent, 'p', 'Declared order by agent. Select an event to see its synchronization edges.');
  const agents = new Map();
  const buttons = new Map();
  for (const event of data.events) {
    if (!agents.has(event.agent)) {
      const lane = add(parent, 'div');
      add(lane, 'code', event.agent);
      agents.set(event.agent, lane);
    }
    const button = add(agents.get(event.agent), 'button', event.name);
    buttons.set(event.name, button);
    button.onclick = () => selectEvent(event);
    if (conflict && [conflict.before, conflict.after].includes(event.name)) {
      button.className = 'conflict';
    }
  }
  const detail = add(parent, 'div');
  function selectEvent(event) {
    detail.replaceChildren();
    for (const [name, button] of buttons) button.setAttribute('aria-pressed', name === event.name);
    add(detail, 'strong', event.name + ' · ' + event.agent);
    if (event.asynchronous) add(detail, 'p', 'Asynchronous issue');
    for (const key of ['reads', 'writes', 'completes']) {
      if (event[key].length) add(detail, 'p', key + ' · ' + event[key].join(', '));
    }
    const edges = data.syncs.filter(s => s.before === event.name || s.after === event.name);
    if (!edges.length) add(detail, 'p', 'No explicit synchronization edges');
    for (const edge of edges) {
      const next = edge.before === event.name ? edge.after : edge.before;
      const row = add(detail, 'div');
      add(row, 'button', edge.before + ' → ' + edge.after).onclick = () => buttons.get(next)?.click();
      if (edge.endpoints) row.append('Bound agents · ' + edge.endpoints.join(' → ') + ' / ');
      row.append('Participants · ' + edge.participants.join(', ') +
                 ' / Resources · ' + (edge.resources === null ? 'all' : edge.resources.join(', ') || 'control only'));
    }
  }
  const first = buttons.get(conflict?.before) ?? buttons.values().next().value;
  first?.click();
}

function debuggerView(panel, frames) {
  const box = add(panel, 'section');
  box.className = 'stepper';
  const prev = add(box, 'button', '← Back');
  const next = add(box, 'button', 'Next →');
  const headline = add(box, 'strong');
  const content = add(box, 'div');
  let index = frames.length - 1;
  function draw() {
    const item = frames[index];
    prev.disabled = index === 0;
    next.disabled = index === frames.length - 1;
    headline.textContent = index + ' / ' + (frames.length - 1) + ' · ' + item.label;
    content.replaceChildren();
    if (item.refusal) {
      add(content, 'b', 'Refused · go back to inspect the last valid step');
      return;
    }
    for (const [label, frame] of [['Before', frames[index - 1]], ['After', item]]) {
      if (!frame) continue;
      const row = add(content, 'p', index ? label + ' ' : 'Original ');
      for (const loop of frame.nest) {
        const token = add(row, 'code', loop);
        if (index && !frames[frame === item ? index - 1 : index].nest.includes(loop))
          token.className = 'changed';
      }
    }
    add(content, 'div', item.buildable ? 'Buildable' : 'Cannot build');
    if (item.added.length) add(content, 'div', 'Facts added · ' + item.added.join(', '));
    if (item.removed.length) add(content, 'div', 'Facts removed · ' + item.removed.join(', '));
  }
  prev.onclick = () => {index--; draw();};
  next.onclick = () => {index++; draw();};
  draw();
}

function show(data) {
  if (data.launches || data.events) {
    const view = document.createElement('section');
    view.className = 'timeline';
    if (data.launches) launches(view, data.launches);
    else execution(view, data);
    report.replaceChildren(view);
    return;
  }
  if (!Array.isArray(data.variants) || !data.variants.length) throw Error('Expected variants');
  const root = document.createElement('section');
  const recipes = add(root, 'section');
  if (data.executions) {
    const tabs = document.createElement('div');
    root.prepend(tabs);
    const views = new Map();
    function tab(title, view) {
      const button = add(tabs, 'button', title);
      views.set(button, view);
      button.onclick = () => {
        for (const [other, section] of views) {
          other.setAttribute('aria-pressed', other === button);
          section.hidden = other !== button;
        }
      };
    }
    tab('Schedule recipes', recipes);
    for (const [title, plan] of Object.entries(data.executions)) {
      const view = add(root, 'section');
      view.className = 'timeline';
      execution(view, plan);
      tab(title, view);
    }
    tabs.firstChild.click();
  }
  add(recipes, 'code', data.source);
  const tree = {list: add(recipes, 'ul'), steps: new Map()};
  tree.list.className = 'recipes';
  const buttons = new Map();
  const owners = new Map();
  const panel = add(recipes, 'div');
  panel.className = 'evidence';
  const timeline = add(recipes, 'div');
  timeline.className = 'timeline';

  function select(item, focusId) {
    for (const [recipe, button] of buttons) {
      button.setAttribute('aria-pressed', recipe === item);
    }
    // A link in a fact can jump to a recipe inside a collapsed branch.
    for (let node = buttons.get(item); node; node = node.parentElement) {
      if (node.tagName === 'DETAILS') node.open = true;
    }
    panel.replaceChildren();
    add(panel, 'strong', item.name + ' · ' + item.state);
    if (item.steps?.length) debuggerView(panel, item.steps);
    if (item.reason) add(panel, 'p', item.reason);
    if (item.witness) add(panel, 'pre', JSON.stringify(item.witness, null, 2));
    if (item.nest) {
      add(panel, 'p', 'Loop order · ' + item.nest.join(' → '));
      const steps = add(panel, 'pre');
      if (!item.history.length) steps.textContent = 'No schedule changes';
      for (const step of item.history) {
        const operation = /^([a-z_]+)\(/.exec(step);
        if (operation && operations.has(operation[1])) {
          add(steps, 'a', operation[1]).href = 'elements.html#' + operation[1];
          steps.append(step.slice(operation[1].length), '\n');
        } else steps.append(step, '\n');
      }
      add(panel, 'p', item.buildable ? 'Buildable' : 'Cannot build · ' + item.detail);
    }
    add(panel, 'strong', item.facts.length + ' schedule facts');
    let focus;
    for (const row of item.facts) {
      const details = add(panel, 'details');
      const summary = add(details, 'summary', row.kind + ' · ' + row.effective + (row.heuristic ? ' (heuristic)' : ''));
      if (row.id === focusId) {
        details.open = true;
        focus = summary;
      }
      add(details, 'p', row.statement);
      add(details, 'code', row.id);
      add(details, 'p', 'Recorded · ' + row.status + ' / Effective · ' + row.effective);
      for (const id of row.rests_on) {
        const fact = item.facts.find(other => other.id === id);
        if (fact) {
          add(details, 'button', 'Requires · ' + fact.kind).onclick = () => select(item, id);
        } else add(details, 'p', 'Dependency outside this recipe · ' + id);
      }
      if (row.under.length) add(details, 'p', 'Unresolved · ' + row.under.join(', '));
      for (const other of owners.get(row.id)) {
        if (other === item) continue;
        add(details, 'button', 'Same fact ID in ' + other.name).onclick = () => select(other, row.id);
      }
    }
    timeline.replaceChildren();
    if (item.launches) launches(timeline, item.launches);
    if (item.launch_error) add(timeline, 'p', 'Timeline unavailable · ' + item.launch_error);
    if (focus) focus.focus();
  }

  for (const item of data.variants) {
    if (!Array.isArray(item.facts) || !['checked', 'blocked', 'refused'].includes(item.state)
        || !item.name || (item.nest && !Array.isArray(item.nest))) throw Error('Invalid recipe');
    if (item.launches && !item.launches.every(call => Array.isArray(call.events)
        && call.events.every(e => e && typeof e.name === 'string'))) throw Error('Invalid timeline');
    if (item.steps && (!Array.isArray(item.steps) || !item.steps.every((s,i) =>
        typeof s.label === 'string' && ((i === item.steps.length - 1 && i > 0 && s.refusal) ||
        (Array.isArray(s.nest) && Array.isArray(s.added) && Array.isArray(s.removed))))))
      throw Error('Invalid steps');
    const path = item.history ?? ['No recorded history'];
    if (!Array.isArray(path) || !path.every(step => typeof step === 'string')
        || (item.nest && !item.history)) throw Error('Invalid history');
    for (const row of item.facts) {
      if (typeof row.id !== 'string' || !Array.isArray(row.rests_on)
          || !Array.isArray(row.under)) throw Error('Invalid evidence');
      if (!owners.has(row.id)) owners.set(row.id, new Set());
      owners.get(row.id).add(item);
    }
    const leaf = path.reduce(branch, tree);
    const button = add(add(leaf.list, 'li'), 'button', item.name + ' · ' + item.state);
    button.className = item.state;
    buttons.set(item, button);
    button.onclick = () => select(item);
  }
  select(data.variants.find(v => v.state === 'refused') || data.variants[0]);
  report.replaceChildren(root);
}

document.querySelector('#local').onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  error.textContent = '';
  try { show(JSON.parse(await file.text())); }
  catch { error.textContent = 'Open a JSON report produced by inspect_recipes.'; }
};
show(JSON.parse(document.querySelector('#demo').textContent));
