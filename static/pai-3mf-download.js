import { glbTo3mf } from './pai-3mf-export.js';

// Keep the original GLB available even when conversion fails.
export function add3mfDownload(actions, blob, status) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'ui-button ui-outline ui-button-sm';
  button.textContent = 'Download 3MF';
  button.title = 'Geometry only; check size and mesh in your slicer before printing';
  button.addEventListener('click', async () => {
    button.disabled = true;
    status.textContent = 'Converting 3MF…';
    let url;
    try {
      const output = await glbTo3mf(blob);
      if (!actions.isConnected) return;
      url = URL.createObjectURL(output);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'model.3mf';
      document.body.appendChild(link);
      link.click();
      link.remove();
      status.textContent = '3MF ready. Check size and mesh in your slicer.';
    } catch (error) {
      status.textContent = `3MF export failed: ${error.message}`;
    } finally {
      if (url) setTimeout(() => URL.revokeObjectURL(url), 60_000);
      button.disabled = false;
    }
  });
  actions.appendChild(button);
}
