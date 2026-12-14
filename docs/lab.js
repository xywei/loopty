(() => {
  const el = id => document.getElementById(id);
  const show = (id, text) => { el(id).textContent = text; };
  const count = n => n.toLocaleString('en-US');
  const slider = el('copy-number');

  // Addresses count elements. Map iteration runs from least to most recent.
  function simulate(n, t, slots, steps) {
    const cache = new Map();
    let reads = 0, writes = 0, evictions = 0;
    function access(address, store) {
      const line = Math.floor(address / 8);
      const dirty = cache.get(line);
      const hit = cache.delete(line);
      if (!hit) {
        if (store) writes++; else reads++;
        if (cache.size === slots) {
          const oldest = cache.keys().next().value;
          if (cache.get(oldest)) evictions++;
          cache.delete(oldest);
        }
      }
      cache.set(line, store || dirty === true);
      return hit;
    }
    let i, j, read, write;
    for (let k = 0; k < steps; k++) {
      const block = Math.floor(k / (t*t));
      i = Math.floor(block / (n/t))*t + Math.floor(k/t) % t;
      j = (block % (n/t))*t + k % t;
      read = access(i*n + j, false);
      write = access(n*n + j*n + i, true);
    }
    const flush = [...cache.values()].filter(Boolean).length;
    const kib = (reads + writes + evictions + flush) / 16;
    return {cache, i, j, read, write, reads, writes, evictions, flush, kib};
  }

  function grid(name, n, t, base, row, col, cache) {
    const ctx = el(name + '-grid').getContext('2d');
    ctx.clearRect(0,0,480,480);
    const r0 = row - row%16, c0 = col - col%16;
    const line = (r,c) => Math.floor((base + r*n + c)/8);
    for (let y=0; y<16; y++) for (let x=0; x<16; x++) {
      const r = r0+y, c = c0+x, address = line(r,c);
      ctx.fillStyle = r === row && c === col ? '#173631'
        : address === line(row,col) ? '#f5ae55'
        : cache.has(address) ? '#8ec8b6' : '#edf1ed';
      ctx.fillRect(x*30, y*30, 28, 28);
    }
    ctx.strokeStyle = '#794520';
    ctx.lineWidth = 3;
    ctx.strokeRect((col-col%t-c0)*30+2, (row-row%t-r0)*30+2, t*30-5, t*30-5);
    show(name+'-info', 'Rows '+r0+'–'+(r0+15)+' · Cols '+c0+'–'+(c0+15));
  }

  function locality(updateTotals) {
    const n = +el('side').value, t = +el('tile').value;
    const slots = parseInt(el('capacity').value, 10)*16;
    if (updateTotals) {
      const whole = simulate(n,n,slots,n*n);
      const tiled = simulate(n,t,slots,n*n);
      const max = Math.max(whole.kib,tiled.kib);
      const delta = 100*(whole.kib-tiled.kib)/whole.kib;
      show('tile-label',t+' × '+t+' tiles');
      show('savings',delta === 0 ? 'Both orders transfer the same number of bytes.'
        : 'Tiling transfers '+Math.abs(delta).toFixed(1)+'% '+(delta>0?'fewer':'more')+' bytes.');
      const counts = el('counts');
      counts.replaceChildren();
      for (const [key,label,s] of [['whole','Whole rows',whole],['tiled','Tiles',tiled]]) {
        show(key,count(s.kib)+' KiB');
        el(key+'-bar').style.width = (100*s.kib/max)+'%';
        const paragraph = document.createElement('p');
        paragraph.textContent = label+' · '+count(s.reads)+' read misses + '+count(s.writes)+
          ' write misses + '+count(s.evictions)+' dirty evictions + '+count(s.flush)+' final writebacks.';
        counts.append(paragraph);
      }
    }
    const k = +slider.value;
    const {i,j,read,write,cache} = simulate(n,t,slots,k);
    grid('read',n,t,0,i,j,cache);
    grid('write',n,t,n*n,j,i,cache);
    show('copy-label',count(k)+' of '+count(n*n));
    show('access','Read A['+i+', '+j+'] · '+(read?'hit':'miss')+
      '  →  Write B['+j+', '+i+'] · '+(write?'hit':'miss')+
      '  ·  '+cache.size+' of '+slots+' lines resident');
    el('prev-copy').disabled = k === 1;
    el('next-copy').disabled = k === n*n;
    const next = Math.ceil(k/(t*t))*t*t+1;
    el('next-tile').disabled = next > n*n;
    el('next-tile').onclick = () => step(next);
  }
  function step(k) {
    slider.value = k;
    locality(false);
  }
  function resize(t) {
    const n = +el('side').value;
    const select = el('tile');
    select.replaceChildren();
    for (let size=2; size<=n; size*=2) select.add(new Option(size,size));
    select.value = Math.min(n,t);
    slider.max = n*n;
    slider.value = 13;
    locality(true);
  }
  function resetCache() {
    el('side').value = 128;
    el('capacity').value = '4 KiB';
    resize(8);
  }
  el('side').onchange = () => resize(+el('tile').value);
  el('tile').onchange = el('capacity').onchange = () => locality(true);
  slider.oninput = () => locality(false);
  el('prev-copy').onclick = () => step(+slider.value-1);
  el('next-copy').onclick = () => step(+slider.value+1);
  el('reset-cache').onclick = resetCache;
  resetCache();
  el('locality').hidden = false;

  // Leaves and rounded results are all integer-valued binary64 numbers.
  // BigInt(number) retains the actual integer even beyond MAX_SAFE_INTEGER.
  const orders = [
    ['Left to right', '((L + s) + s) + (−L)', (add,L,s) => add(add(add(L,s),s),-L)],
    ['Adjacent pairs', '(L + s) + (s + (−L))', (add,L,s) => add(add(L,s),add(s,-L))],
    ['Cancel first', '(L + (−L)) + (s + s)', (add,L,s) => add(add(L,-L),add(s,s))]
  ];
  let selected = 0;
  const choices = orders.map(([label],index) => {
    const button = document.createElement('button');
    button.append(label,document.createElement('strong'));
    button.onclick = () => { selected = index; reductions(); };
    el('orders').append(button);
    return button;
  });
  const signed = value => value > 0 ? '+'+value : String(value);
  function reductions() {
    const p = +el('power').value, L = 2**p, s = +el('small').value;
    show('terms','L = 2^'+p+' = '+count(BigInt(L))+' · Exact sum = '+2*s);
    el('additions').replaceChildren();
    orders.forEach(([,formula,compute],index) => {
      const active = index === selected;
      function add(a,b) {
        const rounded = a+b;
        if (active) {
          const row = document.createElement('li'), note = document.createElement('span');
          const error = BigInt(rounded)-BigInt(a)-BigInt(b);
          row.textContent = BigInt(a)+' + '+(b<0?'('+BigInt(b)+')':BigInt(b))+' → '+BigInt(rounded);
          note.textContent = error ? 'Local error '+signed(error) : 'Exact';
          if (error) note.className = 'inexact';
          row.append(note);
          el('additions').append(row);
        }
        return rounded;
      }
      const result = compute(add,L,s);
      choices[index].setAttribute('aria-pressed',String(active));
      choices[index].lastChild.textContent = result;
      if (active) {
        show('formula',formula);
        const error = BigInt(result)-BigInt(2*s);
        show('residual',error ? 'Final error '+signed(error)+' · The rounded sum is '+result+'.'
          : 'This order gives the exact sum for these inputs.');
      }
    });
  }
  el('power').oninput = el('small').onchange = reductions;
  el('reset-sum').onclick = () => {
    selected = 0;
    el('power').value = 53;
    el('small').value = 1;
    reductions();
  };
  reductions();
  el('rounding').hidden = false;
})();
