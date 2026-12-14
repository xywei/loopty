(() => {
  const el = id => document.getElementById(id);
  const traces = JSON.parse(el("protocol").textContent);
  const labels = {send:"Start send", receive:"Post receive", sent:"Wait for send", received:"Wait for receive"};
  let step = 0;
  function draw(position) {
    step = position;
    const {ranks, prefix, cycle} = traces[el("ordering").value];
    const done = new Set(prefix.slice(0, step));
    const end = step === prefix.length;
    el("workers").replaceChildren();
    ranks.forEach((events, rank) => {
      const pane = document.createElement("section");
      const heading = document.createElement("strong");
      heading.textContent = "Rank " + rank;
      const list = document.createElement("ol");
      for (const event of events) {
        const row = document.createElement("li");
        const state = done.has(event) ? "done" : event === prefix[step] ? "next"
          : end && cycle.includes(event) ? "blocked" : "";
        row.className = state;
        row.textContent = labels[event.slice(0,-1)] + (state ? " · "+state : "");
        list.append(row);
      }
      const buffers = document.createElement("div");
      const sending = done.has("send"+rank) && !done.has("sent"+rank);
      const input = done.has("received"+rank) ? 11-rank : done.has("receive"+rank) ? "pending" : "empty";
      buffers.textContent = "Out "+(10+rank)+" · "+(sending ? "in use" : "free")+"\nIn · "+input;
      pane.append(heading, list, buffers);
      el("workers").append(pane);
    });
    el("back").disabled = el("rewind").disabled = !step;
    el("advance").disabled = end;
    el("verdict").textContent = step + " of 8 events complete. " + (!end ? "Follow the next highlighted event."
      : cycle.length ? "Deadlock. Both sends need the other rank to post a receive. Try posting both requests first."
      : "Both ranks can read their new value and reuse their outgoing buffer.");
  }
  el("ordering").onchange = el("rewind").onclick = () => draw(0);
  el("advance").onclick = () => draw(step+1);
  el("back").onclick = () => draw(step-1);
  draw(0);
})();
