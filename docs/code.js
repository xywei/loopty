// Keep the source selectable on file:// and when clipboard permission is denied.
for (const button of document.querySelectorAll('.codebar button')) {
  button.hidden = false;
  button.onclick = async () => {
    const source = button.closest('.codehilite').querySelector('pre');
    try {
      await navigator.clipboard.writeText(source.textContent);
      button.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(source);
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = 'Selected';
    }
    setTimeout(() => button.textContent = 'Copy', 1800);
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
