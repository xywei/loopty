(() => {
  const id = name => document.getElementById(name);
  if (!id('graph-data')) return;
  const {plans, costs, flow, inputs, commutes} = JSON.parse(id('graph-data').textContent);
  const network = id('network'), svg = network.querySelector('svg'), reading = id('reading');
  const titles = {wide:'Group barrier', ab:'Direct for a, b', cd:'Direct for c, d',
                  both:'Direct links', broken:'Drop a → b'};
  const edits = [['wide','ab'], ['wide','cd'], ['ab','both'], ['cd','both'], ['both','broken']];
  const positions = {wide:[1,2], ab:[2,1], cd:[2,3], both:[3,2], broken:[4,2]};
  const questions = {
    values:'Which number should arrive? Select a sender or receiver.',
    execution:'Which steps must finish first? Select a step to trace its arrows.',
    derivations:'Which edits preserve the exchange? Select a plan to inspect its evidence.'
  };
  const modes = document.querySelectorAll('[data-graph]');
  const nodes = new Map();
  let view = 'values', selected = 'receive/b', links = [];

  function add(parent, tag, text) {
    const el = document.createElement(tag);
    el.textContent = text;
    parent.append(el);
    return el;
  }

  // Attach arrows to the measured edges so the same diagram works at narrow widths.
  function draw() {
    const bounds = network.getBoundingClientRect();
    const vertical = view === 'derivations';
    svg.replaceChildren();
    for (const [a,b,style] of links) {
      const start = nodes.get(a).getBoundingClientRect(), end = nodes.get(b).getBoundingClientRect();
      const x = start.right - bounds.left - (vertical ? start.width/2 : 0);
      const y = start.bottom - bounds.top - (vertical ? 0 : start.height/2);
      const u = end.left - bounds.left + (vertical ? end.width/2 : 0);
      const v = end.top - bounds.top + (vertical ? 0 : end.height/2);
      const mid = vertical ? (y+v)/2 : (x+u)/2;
      const group = document.createElementNS(svg.namespaceURI, 'g');
      group.setAttribute('class', style);
      const path = document.createElementNS(svg.namespaceURI, 'path');
      path.setAttribute('d', vertical ? `M${x} ${y} C${x} ${mid} ${u} ${mid} ${u} ${v-5}`
                                      : `M${x} ${y} C${mid} ${y} ${mid} ${v} ${u-5} ${v}`);
      const arrow = document.createElementNS(svg.namespaceURI, 'polygon');
      arrow.setAttribute('points', '0,0 -8,-4 -8,4');
      arrow.setAttribute('transform', `translate(${u} ${v}) rotate(${vertical ? 90 : 0})`);
      group.append(path, arrow);
      svg.append(group);
    }
  }

  function choose(key) {
    id('variant').value = key;
    if (plans[key].witness) selected = plans[key].witness.after;
    render();
  }

  function focusStep(name) {
    selected = name;
    render();
    nodes.get(name).focus({preventScroll:true});
  }

  function node(key, label, sub, row, column, span=1) {
    let button = nodes.get(key);
    if (!button) {
      button = add(network, 'button', '');
      nodes.set(key, button);
      button.style.gridArea = row + ' / ' + column + ' / auto / span ' + span;
      button.onclick = () => view === 'derivations' ? choose(key) : focusStep(key);
    }
    button.textContent = label;
    add(button, 'small', sub);
    button.className = '';
    button.setAttribute('aria-pressed', key === (view === 'derivations' ? id('variant').value : selected));
  }

  function render() {
    const key = id('variant').value, plan = plans[key], failure = plan.witness;
    const diamond = view === 'derivations';
    network.classList.toggle('diamond', diamond);
    modes.forEach(button => button.setAttribute('aria-pressed', button.dataset.graph === view));
    id('question').textContent = questions[view];
    reading.replaceChildren();
    reading.classList.toggle('failed', !!failure);
    const note = text => add(reading, 'p', text);
    const related = (label, names) => {
      const row = note(label + ' ');
      if (!names.length) row.append('none');
      for (const n of names) add(row, 'button', n).onclick = () => focusStep(n);
    };
    let edges;
    if (diamond) {
      edges = edits;
      for (const [name, [row, column]] of Object.entries(positions)) {
        const p = plans[name];
        node(name, titles[name], p.witness ? 'Refused' : p.syncs + ' sync edges', row, column, 2);
        if (p.witness) nodes.get(name).classList.add('failed');
      }
      add(reading, 'strong', titles[key] + (failure ? ' · check failed' : ' · order checked'));
      if (plan.output) note('Simulated output for a, b, c, d · ' + Object.values(plan.output).join(', '));
      if (key === 'both' && commutes) note('Both edit orders passed at every step and produced equal execution plans.');
      const [sender, receiver] = flow.find(edge => edge.includes(selected));
      note('Tracking ' + selected + ' · ' + sender + ' → ' + receiver +
           (plan.order.some(([a,b]) => a === sender && b === receiver) ? ' is ordered.' : ' is unordered.'));
    } else {
      const values = view === 'values';
      edges = values ? flow : plan.order;
      for (const [name, cost] of Object.entries(costs)) {
        const [action, worker] = name.split('/');
        const sending = action === 'send';
        const source = flow.find(edge => edge.includes(name))[0].split('/')[1];
        const description = values ? (sending ? 'input ' : 'needs ') + inputs[source]
                                   : cost + (cost === 1 ? ' tick' : ' ticks');
        node(name, (sending ? 'Send ' : 'Receive ') + worker, description,
             Object.keys(inputs).indexOf(worker)+1, sending ? 1 : 3);
      }
      add(reading, 'strong', selected + ' · ' + titles[key]);
      if (values) {
        const [a,b] = flow.find(edge => edge.includes(selected));
        const src = a.split('/')[1], dst = b.split('/')[1];
        note('x/' + src + ' = ' + inputs[src] + ' → slot/' + src + ' → y/' + dst);
        note('The intended value stays the same across all plans.');
      } else {
        related('Predecessors', edges.filter(([,b]) => b === selected).map(([a]) => a));
        related('Successors', edges.filter(([a]) => a === selected).map(([,b]) => b));
        if (plan.critical) {
          const [a,b] = plan.critical;
          const row = note('Critical path · ' + (costs[a]+costs[b]) + ' ticks ');
          const trace = add(row, 'button', a + ' → ' + b);
          trace.className = 'critical';
          trace.onclick = () => focusStep(b);
        }
      }
    }
    if (failure) note('Missing order · ' + failure.before + ' → ' + failure.after +
                      ' · ' + failure.reason + ' on ' + failure.resource);
    const active = diamond ? key : selected;
    links = edges.map(([a,b]) => {
      const linked = a === active || b === active;
      if (linked) nodes.get(a === active ? b : a).classList.add('linked');
      return [a, b, linked ? 'linked' : ''];
    }).sort((a,b) => a[2].localeCompare(b[2]));
    if (view === 'execution') {
      if (failure) links.push([failure.before, failure.after, 'missing']);
      else {
        const [a,b] = plan.critical;
        links = links.filter(([s,r]) => a !== s || b !== r);
        links.push([a,b,'critical']);
      }
    }
    draw();
  }

  for (const [key, title] of Object.entries(titles)) id('variant').add(new Option(title,key));
  id('variant').onchange = event => choose(event.target.value);
  for (const button of modes) button.onclick = () => {
    view = button.dataset.graph;
    nodes.clear();
    network.replaceChildren(svg);
    render();
  };
  id('graphs').hidden = false;
  render();
  new ResizeObserver(draw).observe(network);
})();

// Local reports use a neighborhood view, including cycles and parallel edges.
(() => {
  const id = key => document.getElementById(key);
  const panel = id('portable');
  const modes = {values:'Values', execution:'Execution', derivations:'Derivations'};
  function add(parent, tag, text) {
    const el = document.createElement(tag);
    el.textContent = text;
    parent.append(el);
    return el;
  }
  function validate(data) {
    const text = x => typeof x === 'string';
    const tuple = (xs, length) => Array.isArray(xs) && xs.length === length && xs.every(text);
    if (data.format !== 'loopty.graphs.v1' || !text(data.title)
        || !(data.conflict === null || text(data.conflict))) throw Error('Invalid report');
    for (const mode of Object.keys(modes)) {
      const {caption, nodes, edges} = data.views[mode];
      if (!text(caption) || !nodes || typeof nodes !== 'object' || Array.isArray(nodes)
          || !Object.values(nodes).every(v => tuple(v, 2)) || !Array.isArray(edges)
          || !edges.every(e => tuple(e, 3) && Object.hasOwn(nodes,e[0]) && Object.hasOwn(nodes,e[1]))) {
        throw Error('Invalid graph');
      }
    }
  }
  function show(data, panel, initial, lens = "values") {
    validate(data);
    panel.replaceChildren();
    add(panel, 'strong', data.title);
    if (data.conflict) add(panel, 'p', 'Reported conflict · ' + data.conflict).className = 'conflict';
    const tabs = add(panel, 'div', '');
    const caption = add(panel, 'p', '');
    const select = add(add(panel, 'label', 'Inspect node '), 'select', '');
    const detail = add(panel, 'div', '');
    detail.setAttribute('aria-live', 'polite');
    const buttons = new Map();
    let mode, step = initial;
    const remember = {};
    function focus(key) {
      select.value = key;
      remember[mode] = key;
      if (key.startsWith('step/')) step = key;
      const {nodes, edges} = data.views[mode];
      detail.replaceChildren();
      const connected = (heading, index) => {
        const row = add(detail, 'div', '');
        add(row, 'small', heading);
        for (const edge of edges) {
          if (edge[index] !== key) continue;
          const target = edge[1-index];
          const link = add(row, 'button', nodes[target][0]);
          add(link, 'small', edge[2]);
          link.onclick = () => {focus(target); select.focus({preventScroll:true});};
        }
        if (row.childElementCount === 1) row.append('None');
      };
      connected('Incoming ↓', 1);
      const active = add(detail, 'section', '');
      add(active, 'strong', nodes[key][0]);
      add(active, 'pre', nodes[key][1]);
      connected('↓ Outgoing', 0);
    }
    function open(name) {
      mode = name;
      for (const [key,button] of buttons) button.setAttribute('aria-pressed', key === name);
      const {nodes, edges} = data.views[name];
      const keys = Object.keys(nodes);
      caption.textContent = keys.length + ' nodes · ' + edges.length + ' edges · ' + data.views[name].caption;
      select.replaceChildren();
      keys.forEach((key,i) => select.add(new Option((i+1) + ' · ' + nodes[key][0], key)));
      select.disabled = !keys.length;
      if (keys.length) focus(step && Object.hasOwn(nodes, step) ? step : remember[name] ?? keys[0]);
      else detail.textContent = 'No nodes in this view.';
    }
    for (const [mode,label] of Object.entries(modes)) {
      const b = add(tabs, 'button', label);
      b.onclick = () => open(mode);
      buttons.set(mode,b);
    }
    select.onchange = () => focus(select.value);
    open(lens);
    panel.hidden = false;
  }
  if (id('trace')) {
    const target = id('trace');
    target.addEventListener("inspect-event", ({detail}) => {
      const panel = id('portable');
      const selected = panel.querySelector('button[aria-pressed=true]')?.textContent;
      const lens = Object.keys(modes).find(key => modes[key] === selected);
      show(detail.graph, panel, 'step/'+detail.event, lens);
    });
    return;
  }
  if (id('saved-graphs')) {
    show(JSON.parse(id('saved-graphs').textContent), panel);
    return;
  }
  const file = id('open-graphs'), restore = id('restore-graphs'), error = id('graph-error');
  file.onchange = async () => {
    const input = file.files[0];
    if (!input) return;
    try {
      const data = JSON.parse(await input.text());
      if (input !== file.files[0]) return;
      show(data, panel);
      id('graphs').hidden = true;
      restore.hidden = false;
      error.textContent = '';
    } catch {
      error.textContent = 'Could not open this file. Choose JSON from export_graphs.';
    }
  };
  restore.onclick = () => {
    file.value = '';
    panel.hidden = restore.hidden = true;
    id('graphs').hidden = false;
    error.textContent = '';
  };
})();
