(() => {
  const id = name => document.getElementById(name);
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
