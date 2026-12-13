const report = document.querySelector('#report');
const error = document.querySelector('#error');

function add(parent, tag, text = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

function show(data) {
  const root = document.createElement('section');
  add(root, 'code', data.source);
  const choices = add(root, 'div');
  const panel = add(root, 'div');
  function select(item, button) {
    for (const b of choices.children) b.setAttribute('aria-pressed', b === button);
    panel.replaceChildren();
    if (item.reason) add(panel, 'p', item.reason);
    if (item.witness) add(panel, 'pre', JSON.stringify(item.witness, null, 2));
    if (item.nest) {
      add(panel, 'p', 'Loop order · ' + item.nest.join(' → '));
      add(panel, 'pre', item.history.join('\n') || 'No schedule changes');
      add(panel, 'p', item.buildable ? 'Buildable' : 'Cannot build · ' + item.detail);
    }
    add(panel, 'strong', item.facts.length + ' schedule facts');
    for (const row of item.facts) {
      const details = add(panel, 'details');
      add(details, 'summary', row.kind + ' · ' + row.effective + (row.heuristic ? ' (heuristic)' : ''));
      add(details, 'p', row.statement);
      add(details, 'code', row.id);
      add(details, 'p', 'Recorded · ' + row.status + ' / Effective · ' + row.effective);
      if (row.rests_on.length) add(details, 'p', 'Dependencies · ' + row.rests_on.join(', '));
      if (row.under.length) add(details, 'p', 'Unresolved · ' + row.under.join(', '));
    }
  }
  if (!Array.isArray(data.variants) || !data.variants.length) throw Error('Expected named variants');
  for (const item of data.variants) {
    if (!Array.isArray(item.facts) || !item.state || !item.name) throw Error('Invalid recipe');
    const button = add(choices, 'button', item.name + ' · ' + item.state);
    button.onclick = () => {
      try { select(item, button); } catch { error.textContent = 'Invalid recipe data'; }
    };
  }
  const i = Math.max(0, data.variants.findIndex(v => v.state === 'refused'));
  select(data.variants[i], choices.children[i]);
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
