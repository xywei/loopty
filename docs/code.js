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
