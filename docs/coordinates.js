// The same point is selected in the original array and in traversal order.
(() => {
  const root = document.getElementById('points');
  const factor = root.querySelector('select');
  const order = root.querySelector('input');
  const cells = Array.from({length:15}, (_,i)=>[Math.floor(i/3), i%3]);
  let selected = cells[14];
  function draw(){
    const size = Number(factor.value);
    const row = ([i,j]) => order.checked ? [j,i%size] : [i%size,j];
    const outer = ([i]) => Math.floor(i/size);
    const point = cell => [outer(cell), ...row(cell)];
    const number = cell => {
      const [r,c] = row(cell);
      return (outer(cell)*size*3) + r*(order.checked ? size : 3) + c;
    };
    const original = root.querySelector('#original');
    const tiled = root.querySelector('#blocked');
    original.replaceChildren();
    tiled.replaceChildren();
    function tile(parent, cell){
      const b = document.createElement('button');
      b.type='button';
      b.textContent = cell ? cell.join(', ') : '–';
      b.disabled = !cell;
      b.setAttribute('aria-pressed', cell === selected);
      if (cell) {
        b.dataset.block = outer(cell)%2;
        b.setAttribute('aria-label','Row '+cell[0]+', column '+cell[1]);
        b.onclick = () => {
          selected = cell;
          draw();
          parent.querySelector('[aria-pressed=true]').focus({preventScroll:true});
        };
      } else b.setAttribute('aria-label','Outside the table');
      parent.append(b);
    }
    tiled.style.setProperty('--cols', order.checked ? size : 3);
    for(const cell of cells) tile(original, cell);
    const slots = new Map(cells.map(cell => [number(cell),cell]));
    for(let i=0;i<Math.ceil(5/size)*size*3;i++)tile(tiled,slots.get(i));
    root.querySelector('output').textContent =
      '('+ selected.join(', ')+') → ('+point(selected).join(', ')+') · '+
      (order.checked?'block, column, position':'block, position, column');
  }
  factor.onchange=order.onchange=draw;
  draw();
  root.hidden=false;
})();
