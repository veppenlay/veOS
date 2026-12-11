// Material 9.7 listens for keyup. Forward completed input from paste and IMEs.
function refreshSearch(event) {
  if (!event.isComposing && event.target.matches(".md-search__input")) {
    event.target.dispatchEvent(new KeyboardEvent("keyup"));
  }
}

document.addEventListener("input", refreshSearch);
document.addEventListener("compositionend", refreshSearch);
