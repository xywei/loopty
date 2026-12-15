// Keep the source selectable on file:// and when clipboard permission is denied.
const lesson = [];
for (const button of document.querySelectorAll('.codebar button')) {
  const block = button.closest('.codehilite').querySelector('pre');
  const through = button.classList.contains('through');
  const count = through ? lesson.push(block) : 0;
  const label = button.textContent;
  if (through && !navigator.clipboard) continue;
  button.hidden = false;
  button.onclick = async () => {
    const source = block;
    try {
      await navigator.clipboard.writeText(through
        ? lesson.slice(0, count).map(pre => pre.textContent).join("\n")
        : source.textContent);
      button.textContent = 'Copied';
    } catch {
      if (through) {
        button.textContent = "Copy unavailable";
        setTimeout(() => button.textContent = label, 1800);
        return;
      }
      const range = document.createRange();
      range.selectNodeContents(source);
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = 'Selected';
    }
    setTimeout(() => button.textContent = label, 1800);
  };
}

function openListing() {
  const file = document.getElementById("listing");
  if (file && location.hash === "#listing") file.open = true;
}
addEventListener("hashchange", openListing);
openListing();

// Let readers jump to the schedule or proof in a long single-file example.
// Keep controls outside the source so copying still yields the complete file.
const listing = document.querySelector("#listing .codehilite");
if (listing) {
  const functions = [...listing.querySelectorAll("pre .nf")];
  const picker = document.createElement("select");
  picker.setAttribute("aria-label", "Jump to function");
  picker.add(new Option("Top of file", ""));
  functions.forEach((fn, index) => picker.add(new Option(fn.textContent, index)));
  picker.onchange = () => {
    const pre = listing.querySelector("pre");
    const target = functions[picker.value];
    pre.scrollTop = target ? pre.scrollTop + target.getBoundingClientRect().top
      - pre.getBoundingClientRect().top - pre.clientHeight * .32 : 0;
    pre.scrollLeft = 0;
  };
  listing.querySelector(".codebar button").before(picker);
}
