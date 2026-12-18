async function refreshStatus() {
  const current = document.querySelector("#activity[data-refresh]");
  if (!current) return;
  try {
    if (!document.hidden) {
      const response = await fetch(current.dataset.refresh, {cache: "no-store"});
      if (response.ok) {
        const page = new DOMParser().parseFromString(await response.text(), "text/html");
        const updated = page.querySelector("#activity");
        const token = page.querySelector(".composer input[name=token]");
        if (token) document.querySelector(".composer input[name=token]").value = token.value;
        if (updated && current.outerHTML !== updated.outerHTML) {
          const focused = current.contains(document.activeElement) ? document.activeElement.href : null;
          current.replaceWith(updated);
          if (focused) Array.from(updated.querySelectorAll("a")).find(link => link.href === focused)?.focus();
        }
      }
    }
  } catch (error) {
    if (!(error instanceof TypeError)) throw error;
  } finally {
    window.setTimeout(refreshStatus, 5000);
  }
}
window.setTimeout(refreshStatus, 5000);
