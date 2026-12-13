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

function show(data) {
  if (!Array.isArray(data.variants) || !data.variants.length) throw Error('Expected variants');
  const root = document.createElement('section');
  add(root, 'code', data.source);
  const tree = {list: add(root, 'ul'), steps: new Map()};
  tree.list.className = 'recipes';
  const buttons = new Map();
  const owners = new Map();
  const panel = add(root, 'div');
  panel.className = 'evidence';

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
    if (focus) focus.focus();
  }

  for (const item of data.variants) {
    if (!Array.isArray(item.facts) || !['checked', 'blocked', 'refused'].includes(item.state)
        || !item.name || (item.nest && !Array.isArray(item.nest))) throw Error('Invalid recipe');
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
