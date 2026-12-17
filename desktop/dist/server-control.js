(function () {
  const invoke = window.__TAURI__.core.invoke;
  const form = document.getElementById('controlForm');
  const mode = document.getElementById('controlMode');
  const externalControls = document.getElementById('externalControls');
  const start = document.getElementById('startCommand');
  const stop = document.getElementById('stopCommand');
  const save = document.getElementById('saveControl');
  const status = document.getElementById('status');

  function showStatus(message, error) {
    status.textContent = message;
    status.classList.toggle('error', error);
  }

  function updateMode() {
    externalControls.hidden = mode.value !== 'external';
    start.required = stop.required = !externalControls.hidden;
  }

  mode.addEventListener('change', updateMode);
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    save.disabled = true;
    try {
      await invoke('save_server_control', {
        external: mode.value === 'external',
        start: start.value,
        stop: stop.value,
      });
      showStatus('Server control settings saved.', false);
    } catch (error) {
      showStatus('Could not save settings: ' + error, true);
    } finally {
      save.disabled = false;
    }
  });

  save.disabled = true;
  invoke('get_server_control').then((settings) => {
    mode.value = settings.external ? 'external' : 'bundled';
    start.value = settings.startCommand;
    stop.value = settings.stopCommand;
    updateMode();
    save.disabled = false;
  }).catch((error) => {
    showStatus('Could not load settings: ' + error, true);
  });
})();
