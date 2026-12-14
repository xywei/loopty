(() => {
  const box = document.getElementById("find-step");
  const rows = [...document.querySelectorAll("main table:first-of-type tbody tr")];
  if (!box || !rows.length) return;
  const label = document.createElement("label");
  label.textContent = "Filter by task or tool ";
  const input = document.createElement("input");
  input.type = "search";
  input.placeholder = "Try MPI, camera or CUDA";
  const count = document.createElement("output");
  label.append(input);
  box.append(label, count);
  input.oninput = () => {
    const terms = input.value.trim().toLowerCase().split(/\s+/);
    for (const row of rows) {
      row.hidden = !terms.every(term => row.textContent.toLowerCase().includes(term));
    }
    const n = rows.filter(row => !row.hidden).length;
    count.textContent = n ? " " + n + " of " + rows.length : " No matches. Try a shorter term.";
  };
  input.oninput();
})();
