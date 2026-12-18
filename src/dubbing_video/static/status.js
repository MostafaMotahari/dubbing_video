async function refreshStatus() {
  const current = document.querySelector("#activity[data-refresh]");
  if (!current) return;
  try {
    if (!document.hidden) {
      const response = await fetch(current.dataset.refresh, {cache: "no-store"});
      if (response.status === 404) {
        window.location.assign("/");
        return;
      }
      if (response.ok) {
        const page = new DOMParser().parseFromString(await response.text(), "text/html");
        const updated = page.querySelector("#activity");
        const token = page.querySelector(".composer input[name=token]");
        if (token) document.querySelector(".composer input[name=token]").value = token.value;
        if (updated && current.outerHTML !== updated.outerHTML) {
          const focused = current.contains(document.activeElement) ? document.activeElement : null;
          current.replaceWith(updated);
          if (focused?.id) document.getElementById(focused.id)?.focus();
          else if (focused?.href) Array.from(updated.querySelectorAll("a")).find(link => link.href === focused.href)?.focus();
        }
      }
    }
  } catch (error) {
    if (!(error instanceof TypeError)) throw error;
  } finally {
    window.setTimeout(refreshStatus, 5000);
  }
}
document.addEventListener("submit", event => {
  const message = event.target.dataset.confirm;
  if (message && !window.confirm(message)) event.preventDefault();
});
const sourceInput = document.getElementById("url");
const downloader = document.getElementById("downloader");
if (sourceInput && downloader) {
  const youtubeHosts = JSON.parse(downloader.dataset.youtubeHosts);
  function updateDownloader() {
    const value = sourceInput.value.trim();
    downloader.disabled = false;
    if (!value) return;
    try {
      const url = new URL(value.includes("://") ? value : "https://" + value);
      downloader.disabled = !youtubeHosts.includes(url.hostname);
    } catch {
      // Leave the selector available while the URL is being edited.
    }
  }
  sourceInput.addEventListener("input", updateDownloader);
  updateDownloader();
}
window.setTimeout(refreshStatus, 5000);
