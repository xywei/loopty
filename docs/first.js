(() => {
  const byId = id => document.getElementById(id);
  const values = [8, 3, 9, 6, 2, 7];
  const orders = {row:[0,1,2,3,4,5], column:[0,3,1,4,2,5], tile:[0,1,3,4,2,5]};
  const progress = byId('progress');
  const buttons = document.querySelectorAll('#walk [data-mode]');
  let mode = 'row';
  function draw(n) {
    progress.value = n;
    const order = orders[mode], last = order[n-1];
    const cells = values.map((v,i) => {
      const cell = document.createElement('span');
      cell.textContent = v;
      if (i === last) cell.className = 'now';
      return cell;
    });
    byId('fromGrid').replaceChildren(...cells);
    byId('toGrid').replaceChildren(...orders.column.map(i => {
      const copy = cells[i].cloneNode(true);
      if (order.indexOf(i) >= n) copy.textContent = '·';
      return copy;
    }));
    buttons.forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === mode));
    byId('prev').disabled = n === 0;
    byId('next').disabled = byId('finish').disabled = n === 6;
    const row = Math.floor(last/3), col = last%3;
    byId('where').textContent = n ? n+' of 6 · Copy '+values[last]+' from ['+row+', '+col+'] to ['+col+', '+row+'].' : 'Both rows are ready. Choose the first copy.';
  }
  buttons.forEach(b => b.onclick = () => {mode = b.dataset.mode; draw(+progress.value);});
  progress.oninput = () => draw(+progress.value);
  byId('prev').onclick = () => draw(+progress.value-1);
  byId('next').onclick = () => draw(+progress.value+1);
  byId('finish').onclick = () => draw(6);
  byId('walk').hidden = false;
  draw(1);
})();
