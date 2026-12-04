const fileInput = document.querySelector('#file');
if (fileInput) {
  fileInput.addEventListener('change', () => {
    const file = fileInput.files[0];
    document.querySelector('.file-status').textContent = file ? file.name : 'Up to 2,400 editable words';
  });
}

document.addEventListener('submit', event => {
  const message = event.target.dataset.confirm;
  if (message && !window.confirm(message)) {
    event.preventDefault();
  }
});

async function refreshRun() {
  const panel = document.querySelector('[data-poll]');
  if (!panel) return;
  try {
    const response = await fetch(panel.dataset.poll, {cache: 'no-store'});
    if (response.ok) {
      const template = document.createElement('template');
      template.innerHTML = await response.text();
      const next = template.content.querySelector('#run-panel');
      // Retain focus and avoid announcing unchanged status on every poll.
      if (next && next.outerHTML !== panel.outerHTML) {
        const focused = panel.contains(document.activeElement) ? document.activeElement.textContent : null;
        panel.replaceWith(next);
        if (focused) [...next.querySelectorAll('button')].find(button => button.textContent === focused)?.focus();
      }
    } else if (response.status === 404) {
      window.location.assign('/');
      return;
    }
  } catch {
    // A connection can drop while the server is checking the models.
  }
  window.setTimeout(refreshRun, 750);
}
window.setTimeout(refreshRun, 500);
