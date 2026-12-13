const cases = JSON.parse(document.getElementById('cases').textContent);
const paper = document.getElementById('paper');
const handoff = document.getElementById('handoff');
const buttons = paper.querySelectorAll('[data-step]');
let run = [];

function render() {
  const {orders, witness} = cases[handoff.checked ? 'wait' : 'free'];
  const possible = orders.filter(order => run.every((name, i) => name === order[i]));
  for (const button of buttons) {
    const name = button.dataset.step;
    const turn = run.indexOf(name);
    button.disabled = !possible.some(order => order[run.length] === name);
    button.classList.toggle('done', turn >= 0);
    button.querySelector('small').textContent = turn >= 0 ? 'Step ' + (turn + 1)
      : !button.disabled ? 'Ready' : !run.includes('write x') ? 'Needs x' : 'Waiting for B';
  }

  // Replay the arithmetic in the chosen order. Later writes cannot change a saved total.
  let x = 0, y = 0, total = null;
  for (const step of run) {
    if (step === 'write x') x = 4;
    if (step === 'write y') y = 7;
    if (step === 'add') total = x + y;
  }
  const signal = document.getElementById('signal');
  signal.textContent = !handoff.checked ? 'No handoff to A' : y ? '← A received the signal' : 'B will signal A after writing';
  signal.classList.toggle('sent', handoff.checked && y > 0);
  document.getElementById('box-x').textContent = x;
  document.getElementById('box-y').textContent = y;
  document.getElementById('box-total').textContent = total ?? '–';
  document.getElementById('run').textContent = 'This run · ' + (run.join(' → ') || 'Choose either worker to start');
  let note = 'Both x and y start at zero. Choose a ready step.';
  if (total === 4) note = y ? 'A saved 4 + 0. B’s 7 came too late.' : 'A read 0 from y. Let B write 7 now.';
  else if (total === 11) note = witness ? 'You got 11. Start over and try adding before B writes.' : 'You got 11. Start over and swap the two writes.';
  else if (x && y) note = 'Both numbers are ready. A can add them.';
  else if (x) note = handoff.checked ? 'A must wait. Let B write 7.' : 'A can add now, while y still holds 0.';
  else if (y) note = 'B has finished. A still needs to write 4.';
  document.getElementById('observation').textContent = note;

  document.getElementById('judgment').classList.toggle('conflict', !!witness);
  document.getElementById('verdict').textContent = 'Plan check · ' + (witness ? 'Conflict' : 'Order preserved');
  document.getElementById('explain').textContent = witness
    ? 'A can read y before B writes it. One of the three possible orders gives 4.'
    : 'Both possible orders put the two writes before the addition.';
  const detail = document.getElementById('witness');
  detail.hidden = !witness;
  if (witness) detail.textContent = 'Witness · missing order ' + witness.before + ' → ' + witness.after +
      ' · ' + witness.reason + ' on ' + witness.resource;
}

function restart() {
  run = [];
  render();
}

for (const button of buttons) {
  button.onclick = () => {
    run.push(button.dataset.step);
    render();
  };
}
handoff.onchange = restart;
document.getElementById('restart').onclick = restart;
render();
paper.hidden = false;
