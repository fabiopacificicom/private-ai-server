// ------------------------------------------------------------------
// Private AI Inference Server — chat UI logic
// ------------------------------------------------------------------

// State
let conversation = [];
let abortController = null;
let genStartTime = null;
let currentMode = 'chat'; // 'chat' | 'image' | 'video' | 'audio'

const els = {
  model: document.getElementById('model'),
  modelMeta: document.getElementById('modelMeta'),
  modelDetails: document.getElementById('modelDetails'),
  messages: document.getElementById('messages'),
  message: document.getElementById('message'),
  submit: document.getElementById('submit'),
  stop: document.getElementById('stopBtn'),
  stream: document.getElementById('streamToggle'),
  status: document.getElementById('serverStatus'),
  gpuMem: document.getElementById('gpuMem'),
  uptime: document.getElementById('uptime'),
  modelCount: document.getElementById('modelCount'),
  tokens: document.getElementById('tokens'),
  tokPerSec: document.getElementById('tokPerSec'),
  genTime: document.getElementById('genTime'),
};

(function () {
  const button = document.getElementById('themeToggle');
  let theme = 'dark';
  try { theme = localStorage.getItem('pai-theme') === 'light' ? 'light' : 'dark'; }
  catch (error) { console.warn('Theme preference unavailable:', error); }
  function applyTheme() {
    document.documentElement.dataset.theme = theme;
    button.setAttribute('aria-label', theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
  }
  applyTheme();
  button.addEventListener('click', () => {
    theme = theme === 'dark' ? 'light' : 'dark';
    applyTheme();
    try { localStorage.setItem('pai-theme', theme); }
    catch (error) { console.warn('Could not save theme preference:', error); }
  });
})();

(function () {
  const panel = document.getElementById('settingsPanel');
  const toggle = document.getElementById('settingsToggle');
  const form = document.getElementById('settingsForm');
  const fields = document.getElementById('settingsFields');
  const save = document.getElementById('settingsSave');
  const status = document.getElementById('settingsStatus');
  const loginBox = document.getElementById('adminLogin');
  const loginStatus = document.getElementById('adminLoginStatus');
  const keyOutput = document.getElementById('keyOutput');
  const csrf = { 'X-Requested-With': 'PrivateAI' };
  let original = {};

  async function adminFetch(url, options = {}) {
    const response = await fetch(url, { ...options, headers: { ...csrf, ...(options.headers || {}) } });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || 'Request failed');
    return body;
  }

  async function renderKeys() {
    const [keyData, enforcement] = await Promise.all([
      adminFetch('/auth/keys'), adminFetch('/auth/enforcement'),
    ]);
    document.getElementById('enforceKeys').checked = enforcement.enabled;
    const list = document.getElementById('keyList');
    list.replaceChildren();
    if (!keyData.keys.length) list.textContent = 'No client keys.';
    keyData.keys.forEach((key) => {
      const row = document.createElement('div');
      row.textContent = key.name + (key.revoked_at ? ' · revoked' : ' · active');
      if (!key.revoked_at) {
        const revoke = document.createElement('button');
        revoke.type = 'button';
        revoke.className = 'btn btn-outline-secondary btn-sm ms-2';
        revoke.textContent = 'Revoke';
        revoke.addEventListener('click', async () => {
          try { await adminFetch('/auth/keys/' + encodeURIComponent(key.id), { method: 'DELETE' }); await renderKeys(); }
          catch (error) { keyOutput.textContent = 'Could not revoke key: ' + error.message; }
        });
        row.appendChild(revoke);
      }
      list.appendChild(row);
    });
  }

  async function loadAdmin() {
    const session = await adminFetch('/auth/session');
    loginBox.hidden = session.authenticated;
    form.hidden = !session.authenticated;
    if (!session.authenticated) {
      document.getElementById('adminLoginHelp').textContent = session.configured ?
        'Sign in as the server administrator.' :
        'Run python src/auth.py locally in the server directory to create the administrator password.';
      return;
    }
    const data = await adminFetch('/settings');
    render(data.settings);
    await renderKeys();
  }

  function render(items) {
    fields.replaceChildren();
    original = {};
    const groups = new Map();
    items.forEach((item) => {
      if (!groups.has(item.group)) {
        const group = document.createElement('section');
        group.className = 'settings-group';
        const heading = document.createElement('h3');
        heading.textContent = item.group;
        group.appendChild(heading);
        fields.appendChild(group);
        groups.set(item.group, group);
      }
      const wrapper = document.createElement('div');
      wrapper.className = 'setting-field';
      const label = document.createElement('label');
      label.htmlFor = 'setting-' + item.name;
      label.textContent = item.name;
      const input = document.createElement('input');
      input.id = label.htmlFor;
      input.name = item.name;
      input.className = 'form-control form-control-sm';
      input.value = item.saved;
      input.autocomplete = 'off';
      const help = document.createElement('div');
      help.className = 'setting-help';
      help.textContent = item.description + (item.examples ? ' Examples: ' + item.examples + '.' : '') + (item.current !== item.saved ?
        ' Running value: ' + item.current + ' (may be overridden at launch).' : '');
      wrapper.append(label, input, help);
      groups.get(item.group).appendChild(wrapper);
      original[item.name] = item.saved;
    });
    save.disabled = false;
  }

  async function open() {
    panel.hidden = false;
    toggle.setAttribute('aria-expanded', 'true');
    status.textContent = '';
    save.disabled = true;
    fields.textContent = 'Loading settings…';
    try {
      await loadAdmin();
      document.getElementById('settingsClose').focus();
    } catch (error) {
      loginStatus.textContent = 'Could not load settings: ' + error.message;
    }
  }
  function close() {
    panel.hidden = true;
    toggle.setAttribute('aria-expanded', 'false');
    document.getElementById('adminPassword').value = '';
    keyOutput.textContent = '';
    toggle.focus();
  }
  toggle.addEventListener('click', () => panel.hidden ? open() : close());
  document.getElementById('settingsClose').addEventListener('click', close);
  document.getElementById('adminLoginForm').addEventListener('submit', async (event) => {
    event.preventDefault();
    const password = document.getElementById('adminPassword');
    loginStatus.textContent = '';
    try {
      await adminFetch('/auth/login', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ password: password.value }) });
      password.value = '';
      await loadAdmin();
      refreshModels();
    } catch (error) { loginStatus.textContent = 'Sign in failed: ' + error.message; }
  });
  document.getElementById('adminLogout').addEventListener('click', async () => {
    try { await adminFetch('/auth/logout', { method: 'POST' }); keyOutput.textContent = ''; await loadAdmin(); refreshModels(); }
    catch (error) { keyOutput.textContent = 'Sign out failed: ' + error.message; }
  });
  document.getElementById('createKey').addEventListener('click', async () => {
    try {
      const result = await adminFetch('/auth/keys', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: document.getElementById('clientName').value }) });
      keyOutput.textContent = 'Copy this key now; it will not be shown again: ' + result.key;
      document.getElementById('clientName').value = '';
      await renderKeys();
    } catch (error) { keyOutput.textContent = 'Could not create key: ' + error.message; }
  });
  document.getElementById('enforceKeys').addEventListener('change', async (event) => {
    try {
      await adminFetch('/auth/enforcement', { method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: event.target.checked }) });
      keyOutput.textContent = 'API key enforcement updated.';
    } catch (error) {
      event.target.checked = !event.target.checked;
      keyOutput.textContent = 'Could not update enforcement: ' + error.message;
    }
  });
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const changes = {};
    for (const input of fields.querySelectorAll('input')) {
      if (input.value !== original[input.name]) changes[input.name] = input.value;
    }
    if (!Object.keys(changes).length) { status.textContent = 'No changes to save.'; return; }
    save.disabled = true;
    status.textContent = 'Saving…';
    try {
      const response = await fetch('/settings', {
        method: 'PUT', headers: { 'Content-Type': 'application/json', ...csrf },
        body: JSON.stringify({ values: changes }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || 'Save failed');
      Object.assign(original, changes);
      status.textContent = body.message;
    } catch (error) {
      status.textContent = 'Could not save settings: ' + error.message;
    } finally { save.disabled = false; }
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !panel.hidden) {
      event.stopImmediatePropagation();
      close();
    }
  }, true);
})();

// ------------------------------------------------------------------
// Sidebar collapse toggle
// ------------------------------------------------------------------
(function () {
  const btn = document.getElementById('sidebarToggleBtn');
  if (!btn) return;
  // Restore persisted state
  try {
    if (localStorage.getItem('pai-sidebar-collapsed') === '1') {
      document.body.classList.add('sidebar-collapsed');
    }
  } catch (e) { /* ignore */ }
  btn.addEventListener('click', () => {
    const collapsed = document.body.classList.toggle('sidebar-collapsed');
    try {
      localStorage.setItem('pai-sidebar-collapsed', collapsed ? '1' : '0');
    } catch (e) { /* ignore */ }
  });
})();

(function () {
  const button = document.getElementById('mobileSidebarToggle');
  function setOpen(open) {
    document.body.classList.toggle('mobile-sidebar-open', open);
    button.setAttribute('aria-expanded', String(open));
    button.setAttribute('aria-label', open ? 'Close workspace menu' : 'Open workspace menu');
  }
  button.addEventListener('click', () => setOpen(!document.body.classList.contains('mobile-sidebar-open')));
  document.getElementById('mobileSidebarClose').addEventListener('click', () => {
    setOpen(false);
    button.focus();
  });
  document.querySelector('.main').addEventListener('click', (event) => {
    if (!button.contains(event.target) && document.body.classList.contains('mobile-sidebar-open')) setOpen(false);
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && document.body.classList.contains('mobile-sidebar-open')) {
      setOpen(false);
      button.focus();
    }
  });
})();

(function () {
  const panel = document.getElementById('activityPanel');
  const toggle = document.getElementById('activityToggle');
  const handle = document.getElementById('activityResize');
  let width = 300;

  function setOpen(open) {
    panel.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
    toggle.setAttribute('aria-label', open ? 'Close activity panel' : 'Open activity panel');
  }
  function setWidth(value) {
    const sidebar = document.getElementById('workspaceSidebar').getBoundingClientRect().width;
    const max = Math.floor(Math.max(260, Math.min(480, window.innerWidth - sidebar - 320)));
    width = Math.round(Math.max(260, Math.min(max, value)));
    panel.style.setProperty('--activity-width', width + 'px');
    handle.setAttribute('aria-valuemax', String(max));
    handle.setAttribute('aria-valuenow', String(width));
  }
  setOpen(window.matchMedia('(min-width: 960px)').matches);
  setWidth(width);
  toggle.addEventListener('click', () => setOpen(panel.hidden));
  document.getElementById('activityClose').addEventListener('click', () => {
    setOpen(false);
    toggle.focus();
  });
  handle.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    const startX = event.clientX;
    const startWidth = width;
    handle.setPointerCapture(event.pointerId);
    function move(moveEvent) { setWidth(startWidth + startX - moveEvent.clientX); }
    function end() {
      handle.removeEventListener('pointermove', move);
      handle.removeEventListener('pointerup', end);
      handle.removeEventListener('pointercancel', end);
    }
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', end);
    handle.addEventListener('pointercancel', end);
  });
  handle.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      setWidth(width + (event.key === 'ArrowLeft' ? 20 : -20));
    }
  });
  window.addEventListener('resize', () => setWidth(width));
  document.getElementById('sidebarToggleBtn').addEventListener('click', () => setWidth(width));
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !panel.hidden &&
        document.getElementById('monitorPanel').hidden &&
        document.getElementById('settingsPanel').hidden) {
      setOpen(false);
      toggle.focus();
    }
  });
})();

// ------------------------------------------------------------------
// Helpers
// ------------------------------------------------------------------
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/\n/g, '<br>');
}

function fmtBytes(n) {
  if (!n) return '—';
  const gb = n / (1024 ** 3);
  if (gb >= 1) return gb.toFixed(1) + ' GB';
  return (n / (1024 ** 2)).toFixed(1) + ' MB';
}

function fmtUptime(sec) {
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return h + 'h ' + m + 'm';
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

function updateWelcome() {
  document.querySelector('.welcome').hidden = currentMode !== 'chat' || els.messages.childElementCount > 0;
}

// ------------------------------------------------------------------
// Request and resource monitor
// ------------------------------------------------------------------
(function () {
  const panel = document.getElementById('monitorPanel');
  const toggle = document.getElementById('monitorToggle');
  const live = document.getElementById('monitorLive');
  const logs = document.getElementById('monitorLogs');
  const gpu = document.getElementById('monitorGpu');
  const fit = document.getElementById('monitorFit');
  const loaded = document.getElementById('monitorModels');
  const expand = document.getElementById('monitorExpand');
  const chartLine = document.getElementById('gpuChartLine');
  const chartArea = document.getElementById('gpuChartArea');
  const chartPoint = document.getElementById('gpuChartPoint');
  const chartPulse = document.getElementById('gpuChartPulse');
  const chartValue = document.getElementById('gpuChartValue');
  const gpuSamples = [];
  let models = [];
  let resources = null;
  let timer = null;
  let refreshing = false;
  let generation = 0;

  function renderChart(device) {
    if (!device || !device.total_bytes) {
      gpuSamples.length = 0;
      chartLine.setAttribute('d', '');
      chartArea.setAttribute('d', '');
      chartPoint.setAttribute('visibility', 'hidden');
      chartPulse.setAttribute('visibility', 'hidden');
      chartValue.textContent = 'No data';
      return;
    }
    const percent = Math.max(0, Math.min(100, 100 * (device.total_bytes - device.free_bytes) / device.total_bytes));
    gpuSamples.push(percent);
    if (gpuSamples.length > 60) gpuSamples.shift();
    const points = gpuSamples.map((sample, index) => ({
      x: 300 * index / 59,
      y: 90 - sample * 0.8,
    }));
    const path = points.map((point, index) => (index ? 'L' : 'M') + point.x + ' ' + point.y).join(' ');
    const last = points[points.length - 1];
    chartLine.setAttribute('d', path);
    chartArea.setAttribute('d', path + ' L' + last.x + ' 90 L0 90 Z');
    [chartPoint, chartPulse].forEach((point) => {
      point.setAttribute('cx', last.x);
      point.setAttribute('cy', last.y);
      point.setAttribute('visibility', 'visible');
    });
    chartValue.textContent = percent.toFixed(1) + '% used';
  }

  function setExpanded(expanded) {
    panel.classList.toggle('monitor-expanded', expanded);
    expand.setAttribute('aria-pressed', String(expanded));
    expand.setAttribute('aria-label', expanded ? 'Restore monitor' : 'Expand monitor');
    expand.title = expanded ? 'Restore monitor' : 'Expand monitor';
  }

  function renderFit() {
    const model = models.find((item) => item.model === els.model.value);
    if (!els.model.value) { fit.textContent = 'Select a model.'; return; }
    if (!model) { fit.textContent = 'Model details unavailable.'; return; }
    const device = resources && resources.devices[0];
    const size = model.size_bytes;
    let text = model.model + '\nPath: ' + (model.local_path || 'Unknown') + '\n';
    if (resources && resources.loaded_models.some((item) => item.model === model.model)) {
      text += 'Already loaded; free GPU memory excludes its existing allocation. ' +
        'Actual CPU layer placement is not available from every backend.';
    } else if (!device || !size) {
      text += 'GPU fit and CPU offload: unknown (GPU memory or model size unavailable).';
    } else {
      text += 'Disk size: ' + fmtBytes(size) + '; free GPU: ' + fmtBytes(device.free_bytes) + '.\n';
      text += size <= device.free_bytes
        ? 'Weights may fit on GPU; runtime and context memory are additional.'
        : 'Weights exceed free GPU memory; CPU offload may be required.';
      const count = resources.gguf_estimated_layers;
      if (count && String(model.local_path || '').toLowerCase().endsWith('.gguf') &&
          resources.gguf_gpu_layers === 'auto') {
        const gpuLayers = Math.max(0, Math.min(count, Math.floor(device.free_bytes * 0.85 * count / size)));
        text += '\nEstimated CPU layers: ' + (count - gpuLayers) + ' of ' + count +
          ' (uniform-size approximation; excludes runtime overhead beyond 15%).';
      } else {
        text += '\nCPU layers: unknown until placement can be determined.';
      }
      text += '\nTotal system fit cannot be guaranteed from disk size.';
    }
    fit.textContent = text;
    fit.style.whiteSpace = 'pre-wrap';
  }

  async function refresh() {
    if (refreshing || panel.hidden) return;
    refreshing = true;
    try {
      const requests = [fetch('/monitor/resources')];
      if (live.checked) requests.push(fetch('/auth/requests'));
      const responses = await Promise.all(requests);
      if (responses.some((response) => response.status === 401)) throw new Error('Sign in through Settings to view monitoring.');
      if (responses.some((response) => !response.ok)) throw new Error('Monitor request failed');
      resources = await responses[0].json();
      renderChart(resources.error ? null : resources.devices[0]);
      gpu.textContent = resources.error ? 'GPU monitoring error: ' + resources.error :
        resources.devices.length ? resources.devices.map((d) =>
          d.name + ': ' + fmtBytes(d.total_bytes - d.free_bytes) + ' used / ' +
          fmtBytes(d.total_bytes) + ' total (' + fmtBytes(d.free_bytes) + ' free)').join('\n') :
          'CUDA device memory unavailable.';
      gpu.style.whiteSpace = 'pre-wrap';
      loaded.textContent = resources.loaded_models.length ? resources.loaded_models.map((m) =>
        m.model + ' [' + (m.backend || 'unknown backend') + ']\nPath: ' +
        (m.local_path || 'Unknown') + (m.n_gpu_layers != null ?
          '\nConfigured GPU layers: ' + m.n_gpu_layers : '')).join('\n\n') :
        'No models loaded in this server.';
      loaded.style.whiteSpace = 'pre-wrap';
      renderFit();
      if (live.checked && responses[1]) {
        const data = await responses[1].json();
        logs.textContent = data.requests.reverse().map((r) =>
          new Date(r.created_at * 1000).toISOString() + ' ' +
          (r.actor_type === 'client' ? 'Client: ' + r.client_name :
            r.actor_type === 'admin' ? 'Administrator' : r.actor_type === 'anonymous' ? 'Anonymous' : 'Unknown identity') +
          ' ' + r.method + ' ' + r.path + (r.method === 'GET' && r.path === '/health' ? ' [health check]' : '') +
          ' status=' + r.status + ' latency=' + r.latency_ms + ' ms' +
          (r.model ? ' model=' + r.model : '') + ' tokens=' +
          (r.input_tokens == null ? '?' : r.input_tokens) + '/' +
          (r.output_tokens == null ? '?' : r.output_tokens)).join('\n') || 'No requests yet.';
        logs.scrollTop = logs.scrollHeight;
      }
    } catch (error) {
      gpu.textContent = 'Monitor unavailable: ' + error.message;
      renderChart(null);
    } finally {
      refreshing = false;
    }
  }

  async function open() {
    const opening = ++generation;
    panel.hidden = false;
    toggle.setAttribute('aria-expanded', 'true');
    try {
      const response = await fetch('/models');
      if (!response.ok) throw new Error('Model list request failed');
      models = (await response.json()).models || [];
    } catch (error) {
      fit.textContent = 'Model list unavailable: ' + error.message;
    }
    await refresh();
    if (!panel.hidden && opening === generation) timer = setInterval(refresh, 2000);
  }
  function close() {
    generation++;
    panel.hidden = true;
    toggle.setAttribute('aria-expanded', 'false');
    setExpanded(false);
    renderChart(null);
    clearInterval(timer);
    timer = null;
  }
  toggle.addEventListener('click', () => panel.hidden ? open() : close());
  document.getElementById('monitorClose').addEventListener('click', close);
  expand.addEventListener('click', () => setExpanded(!panel.classList.contains('monitor-expanded')));
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !panel.hidden) {
      if (panel.classList.contains('monitor-expanded')) setExpanded(false);
      else { close(); toggle.focus(); }
    }
  });
  live.addEventListener('change', () => { if (live.checked) refresh(); });
  els.model.addEventListener('change', renderFit);
})();

// ------------------------------------------------------------------
// Model list + server health
// ------------------------------------------------------------------
function renderHealth(health) {
  const gpuUsed = health.gpu_memory_total_bytes - health.gpu_memory_free_bytes;
  const hasDeviceMemory = health.gpu_memory_free_bytes != null && health.gpu_memory_total_bytes != null;
  document.getElementById('gpuLabel').textContent = hasDeviceMemory ? 'GPU used' : 'Torch allocated';
  els.gpuMem.textContent = hasDeviceMemory
    ? (gpuUsed === 0 ? '0 MB' : fmtBytes(gpuUsed))
    : health.gpu_memory_allocated_mb != null ? health.gpu_memory_allocated_mb.toFixed(0) + ' MB' : '—';
  els.uptime.textContent = fmtUptime(health.uptime_seconds || 0);
  document.getElementById('queueStatus').textContent =
    'Inference: ' + (health.infer_active == null ? 'unknown' : health.infer_active ? 'active' : 'idle') +
    ' · ' + (health.infer_queued ?? '—') + ' waiting · Downloads: ' +
    (health.downloads_active ?? '—') + ' active / ' + (health.downloads_queued ?? '—') + ' queued';
  els.status.textContent = (health.status || 'unknown') + ' · ' + els.modelCount.textContent + ' models';
  els.status.className = health.status === 'healthy' ? 'badge bg-success' : 'badge bg-secondary';
}

async function refreshHealth() {
  if (document.hidden) return;
  try {
    const response = await fetch('/health');
    if (!response.ok) throw new Error('Health request failed: ' + response.status);
    renderHealth(await response.json());
  } catch (error) {
    els.status.textContent = 'Health unavailable';
    els.status.className = 'badge bg-danger';
    els.gpuMem.textContent = '—';
    els.uptime.textContent = '—';
    document.getElementById('queueStatus').textContent = 'Health unavailable: ' + error.message;
  }
}

async function refreshModels() {
  try {
    const [tagsRes, healthRes] = await Promise.all([
      fetch('/api/tags'),
      fetch('/health'),
    ]);
    if (!tagsRes.ok || !healthRes.ok) throw new Error('Model or health request failed');
    const tags = await tagsRes.json();
    const health = await healthRes.json();
    const models = tags.models || [];
    const services = tags.services || {};

    const prev = els.model.value;
    els.model.innerHTML = '<option value="">Select a model</option>';

    // Group models by modality
    const groups = {
      chat: [],
      vision: [],
      imagegen: [],
      video: [],
      voice: [],
      embeddings: [],
      unknown: [],
    };
    models.forEach((m) => {
      const mod = m.modality || 'unknown';
      if (!groups[mod]) groups[mod] = [];
      groups[mod].push(m);
    });

    const groupLabels = {
      chat: 'Chat',
      vision: 'Vision',
      imagegen: 'Image Gen',
      video: 'Video Gen',
      voice: 'Voice',
      embeddings: 'Embeddings',
      unknown: 'Other',
    };
    const groupOrder = ['chat', 'vision', 'imagegen', 'video', 'voice', 'embeddings', 'unknown'];

    groupOrder.forEach((mod) => {
      const list = groups[mod];
      if (!list || list.length === 0) return;
      const og = document.createElement('optgroup');
      og.label = groupLabels[mod];
      list.forEach((m) => {
        const opt = document.createElement('option');
        opt.value = m.model;
        opt.text = m.name;
        // All modalities are selectable — the active mode (Chat/Image/Audio)
        // determines how the selected model is used. Image/voice models route
        // to the sibling servers in Image/Audio mode.
        og.appendChild(opt);
      });
      els.model.appendChild(og);
    });

    if (prev) els.model.value = prev;
    els.modelCount.textContent = models.length;

    renderHealth(health);
    renderServices(services);
    updateModelMeta();
    fetch('/status').then((response) => {
      if (response.status === 401) throw new Error('Sign in through Settings to view backends');
      if (!response.ok) throw new Error('Status request failed: ' + response.status);
      return response.json();
    }).then((status) => {
      const available = [
        status.vllm_available && 'vLLM',
        status.transformers_available && 'Transformers',
        status.llama_cpp_available && 'llama.cpp',
      ].filter(Boolean);
      document.getElementById('backendStatus').textContent = 'Backends: ' + (available.join(', ') || 'none available');
    }).catch((error) => {
      document.getElementById('backendStatus').textContent = 'Backend status unavailable: ' + error.message;
    });
  } catch (err) {
    console.error(err);
    els.status.textContent = 'Server unreachable';
    els.status.className = 'badge bg-danger';
  }
}

// ------------------------------------------------------------------
// Sibling services panel + setup wizard (Level 2 & 3)
// ------------------------------------------------------------------
const SERVICE_LABELS = {
  imagegen: { name: 'Open Fantasia', port: 8765, icon: 'fa-image' },
  video: { name: 'Open Fantasia', port: 8765, icon: 'fa-video' },
  voice: { name: 'Olly Voice', port: 8766, icon: 'fa-microphone' },
};

function renderServices(services) {
  const panel = document.getElementById('servicesPanel');
  if (!panel) return;
  const keys = Object.keys(services || {});
  if (keys.length === 0) {
    panel.innerHTML = '<div class="small" style="color:var(--text-muted)">No sibling services configured.</div>';
    return;
  }
  let html = '';
  keys.forEach((key) => {
    const svc = services[key];
    const label = SERVICE_LABELS[key] || { name: svc.service || key, icon: 'fa-cube' };
    const available = svc.available;
    const badge = available
      ? '<span class="badge bg-success">available</span>'
      : '<span class="badge bg-warning text-dark">install</span>';
    html +=
      '<div class="svc">' +
      '<span class="svc-name"><i class="fas ' + label.icon + ' me-1"></i>' + (label.name || svc.service) + '</span>' +
      badge +
      '</div>';
    if (!available && svc.install) {
      html +=
        '<div class="d-flex align-items-center gap-2 mt-1">' +
        '<code style="font-size:0.65rem; flex:1; word-break:break-all;">' + escapeHtml(svc.install) + '</code>' +
        '<button class="svc-install-btn" data-copy="' + escapeHtml(svc.install) + '"><i class="fas fa-copy"></i></button>' +
        '</div>';
    }
  });
  panel.innerHTML = html;
  // Wire copy buttons
  panel.querySelectorAll('.svc-install-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      navigator.clipboard.writeText(btn.dataset.copy);
      const orig = btn.innerHTML;
      btn.innerHTML = '<i class="fas fa-check"></i>';
      setTimeout(() => { btn.innerHTML = orig; }, 1200);
    });
  });
}

async function openSetupWizard() {
  const body = document.getElementById('setupWizardBody');
  body.innerHTML = '<div class="small" style="color:var(--text-muted)">Loading…</div>';
  try {
    const res = await fetch('/services');
    const services = await res.json();
    const keys = Object.keys(services || {});
    if (keys.length === 0) {
      body.innerHTML = '<div class="small" style="color:var(--text-muted)">No sibling services configured.</div>';
      return;
    }
    let html = '<div class="small mb-2" style="color:var(--text-muted)">' +
      'This server is the text/vision brain. Image generation and voice are handled by sibling servers. ' +
      'Install and start them below.</div>';
    keys.forEach((key) => {
      const svc = services[key];
      const label = SERVICE_LABELS[key] || { name: svc.service || key, icon: 'fa-cube' };
      const available = svc.available;
      const badge = available
        ? '<span class="badge bg-success">running</span>'
        : '<span class="badge bg-warning text-dark">not running</span>';
      html +=
        '<div class="wizard-svc">' +
        '<div class="d-flex align-items-center justify-content-between">' +
        '<span class="svc-name"><i class="fas ' + label.icon + ' me-1"></i>' + (label.name || svc.service) + '</span>' +
        badge +
        '</div>' +
        '<div class="small mt-1" style="color:var(--text-muted)">' + (svc.url || '') + '</div>' +
        (svc.install
          ? '<code>' + escapeHtml(svc.install) +
            ' <button class="svc-install-btn" data-copy="' + escapeHtml(svc.install) + '"><i class="fas fa-copy"></i></button></code>'
          : '') +
        '</div>';
    });
    body.innerHTML = html;
    body.querySelectorAll('.svc-install-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        navigator.clipboard.writeText(btn.dataset.copy);
        const orig = btn.innerHTML;
        btn.innerHTML = '<i class="fas fa-check"></i>';
        setTimeout(() => { btn.innerHTML = orig; }, 1200);
      });
    });
  } catch (err) {
    body.innerHTML = '<div class="small" style="color:var(--danger)">Failed to load services: ' + escapeHtml(err.message) + '</div>';
  }
}

function updateModelMeta() {
  const name = els.model.value;
  if (!name) {
    els.modelDetails.hidden = true;
    return;
  }
  els.modelDetails.hidden = false;
  els.modelMeta.textContent = 'Loading model details…';
  fetch('/models')
    .then((r) => {
      if (!r.ok) throw new Error('Model details request failed');
      return r.json();
    })
    .then((data) => {
      if (els.model.value !== name) return;
      const m = (data.models || []).find((x) => x.model === name);
      if (m) {
        let html =
          'Backend: <b>' + (m.backend || '—') + '</b><br>' +
          'Modality: <b>' + (m.modality || 'unknown') + '</b><br>' +
          'Size: <b>' + fmtBytes(m.size_bytes) + '</b><br>' +
          'Loaded: <b>' + (m.loaded ? 'yes' : 'no') + '</b>';
        // Show a hint for models handled by sibling servers
        if (m.modality === 'imagegen') {
          html += '<br><span style="color:var(--warning)">→ Open Fantasia (:8765)</span>';
        } else if (m.modality === 'voice') {
          html += '<br><span style="color:var(--warning)">→ Olly Voice (:8766)</span>';
        }
        els.modelMeta.innerHTML = html;
      } else {
        els.modelMeta.textContent = 'Model details unavailable.';
      }
    })
    .catch((error) => {
      if (els.model.value === name) els.modelMeta.textContent = 'Could not load model details: ' + error.message;
    });
}

// ------------------------------------------------------------------
// Rendering
// ------------------------------------------------------------------
function addMessage(role, content, stats) {
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + (role === 'user' ? 'user' : 'assistant');

  // Split out reasoning (think) blocks
  let body = content;
  const thinkMatch = content.match(/^ thinking([\s\S]*?)<\/think>/);
  if (thinkMatch) {
    const thinkDiv = document.createElement('div');
    thinkDiv.className = 'think';
    thinkDiv.innerHTML = escapeHtml(thinkMatch[1].trim());
    wrap.appendChild(thinkDiv);
    body = content.slice(thinkMatch[0].length);
  }

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = body.trim();
  wrap.appendChild(bubble);

  if (stats) {
    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = stats;
    wrap.appendChild(meta);
  }

  // Copy button for assistant messages
  if (role !== 'user') {
    const copyBtn = document.createElement('button');
    copyBtn.className = 'copy-btn';
    copyBtn.innerHTML = '<i class="fas fa-copy"></i> Copy';
    copyBtn.addEventListener('click', () => {
      navigator.clipboard.writeText(content);
      copyBtn.innerHTML = '<i class="fas fa-check"></i> Copied';
      setTimeout(() => {
        copyBtn.innerHTML = '<i class="fas fa-copy"></i> Copy';
      }, 1500);
    });
    wrap.appendChild(copyBtn);
  }

  els.messages.appendChild(wrap);
  updateWelcome();
  scrollToBottom();
}

function addWritingIndicator() {
  const w = document.createElement('div');
  w.className = 'writing';
  w.id = 'writing';
  w.textContent = 'Writing';
  els.messages.appendChild(w);
  scrollToBottom();
}

function removeWritingIndicator() {
  const w = document.getElementById('writing');
  if (w) w.remove();
}

// ------------------------------------------------------------------
// Generation stats
// ------------------------------------------------------------------
function setGenStats(startedAt, evalCount, evalDurationNs) {
  if (startedAt !== genStartTime) return;
  const evalSeconds = evalDurationNs / 1e9;
  els.tokens.textContent = evalCount != null ? evalCount : '—';
  els.tokPerSec.textContent = evalCount != null && evalSeconds > 0
    ? (evalCount / evalSeconds).toFixed(1) : '—';
  els.genTime.textContent = ((performance.now() - startedAt) / 1000).toFixed(1) + 's';
}

function startGenStats(getUsage = () => [null, 0]) {
  const startedAt = performance.now();
  genStartTime = startedAt;
  document.getElementById('genState').textContent = 'Generating · elapsed time';
  setGenStats(startedAt, null, 0);
  const timer = setInterval(() => {
    const [count, duration] = getUsage();
    setGenStats(startedAt, count, duration);
  }, 250);
  return { startedAt, timer };
}

function finishGenStats(stats, state, evalCount = null, evalDurationNs = 0) {
  clearInterval(stats.timer);
  setGenStats(stats.startedAt, evalCount, evalDurationNs);
  if (stats.startedAt === genStartTime)
    document.getElementById('genState').textContent = state + ' · elapsed time';
}

// ------------------------------------------------------------------
// Chat request
// ------------------------------------------------------------------
function buildPayload(userMessage) {
  const selectedModel = els.model.value;
  const stream = els.stream.checked;
  return {
    model: selectedModel,
    stream: stream,
    messages: [
      { role: 'system', content: 'You are a helpful assistant.' },
      ...conversation,
      userMessage,
    ],
  };
}

async function sendChat() {
  const text = els.message.value.trim();
  if (!text) return;
  if (!els.model.value) {
    alert('Please select a model first.');
    return;
  }

  const userMessage = { role: 'user', content: text };
  conversation.push(userMessage);
  addMessage('user', text);
  els.message.value = '';
  addWritingIndicator();
  els.stop.disabled = false;
  let evalCount = null;
  let evalDurationNs = 0;
  let generationState = 'Completed';
  const stats = startGenStats(() => [evalCount, evalDurationNs]);
  const startedAt = stats.startedAt;

  const payload = buildPayload(userMessage);
  abortController = new AbortController();

  try {
    let fullText = '';

    if (payload.stream) {
      // Ollama NDJSON streaming (one JSON object per line)
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: abortController.signal,
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let assistantBubble = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop();
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed) continue;
            const chunk = JSON.parse(trimmed);
            if (chunk.error) throw new Error(chunk.error);
            // Ollama streams message.content deltas
            if (chunk.message && chunk.message.content) {
              fullText += chunk.message.content;
              if (!assistantBubble) {
                assistantBubble = document.createElement('div');
                assistantBubble.className = 'msg assistant';
                const b = document.createElement('div');
                b.className = 'bubble';
                assistantBubble.appendChild(b);
                els.messages.appendChild(assistantBubble);
              }
              assistantBubble.querySelector('.bubble').textContent = fullText;
              scrollToBottom();
            }
            if (chunk.eval_count != null) evalCount = chunk.eval_count;
            if (chunk.eval_duration != null) evalDurationNs = chunk.eval_duration;
            if (chunk.eval_count != null || chunk.eval_duration != null)
              setGenStats(startedAt, evalCount, evalDurationNs);
        }
      }

      // finalize the assistant message
      if (assistantBubble) {
        const stats = '⚡ ' + (evalCount ?? '—') + ' tokens';
        const meta = document.createElement('div');
        meta.className = 'meta';
        meta.textContent = stats;
        assistantBubble.appendChild(meta);
        addCopyButton(assistantBubble, fullText);
      }
      conversation.push({ role: 'assistant', content: fullText });
      setGenStats(startedAt, evalCount, evalDurationNs);
    } else {
      // Non-streaming
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: abortController.signal,
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const data = await res.json();
      fullText = (data.message && data.message.content) || '';
      evalCount = data.eval_count ?? null;
      evalDurationNs = data.eval_duration ?? 0;
      addMessage('assistant', fullText, '⚡ ' + (evalCount ?? '—') + ' tokens');
      conversation.push({ role: 'assistant', content: fullText });
      setGenStats(startedAt, evalCount, evalDurationNs);
    }
  } catch (err) {
    if (err.name === 'AbortError') {
      generationState = 'Stopped';
      addMessage('assistant', '⏹️ Generation stopped.');
    } else {
      generationState = 'Failed';
      console.error(err);
      addMessage('assistant', 'Error: ' + err.message);
    }
  } finally {
    finishGenStats(stats, generationState, evalCount, evalDurationNs);
    removeWritingIndicator();
    els.stop.disabled = true;
  }
}

function addCopyButton(wrap, text) {
  const copyBtn = document.createElement('button');
  copyBtn.className = 'copy-btn';
  copyBtn.innerHTML = '<i class="fas fa-copy"></i> Copy';
  copyBtn.addEventListener('click', () => {
    navigator.clipboard.writeText(text);
    copyBtn.innerHTML = '<i class="fas fa-check"></i> Copied';
    setTimeout(() => {
      copyBtn.innerHTML = '<i class="fas fa-copy"></i> Copy';
    }, 1500);
  });
  wrap.appendChild(copyBtn);
}

// ------------------------------------------------------------------
// Media generation (image / audio) — Level 2 sibling routing
// ------------------------------------------------------------------
function setGenStatus(msg, isError) {
  const el = document.getElementById('generationStatus');
  if (!el) return;
  if (!msg) { el.style.display = 'none'; return; }
  el.style.display = 'block';
  el.textContent = msg;
  el.className = 'gen-status' + (isError ? ' error' : '');
}

function addMediaMessage(kind, blob, url, meta) {
  const wrap = document.createElement('div');
  wrap.className = 'msg assistant';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  if (kind === 'image') {
    const img = document.createElement('img');
    img.className = 'gen-img';
    img.src = url;
    img.alt = 'Generated image';
    bubble.appendChild(img);
  } else if (kind === 'video') {
    const video = document.createElement('video');
    video.className = 'gen-video';
    video.controls = true;
    video.src = url;
    bubble.appendChild(video);
  } else if (kind === 'audio') {
    const audio = document.createElement('audio');
    audio.className = 'gen-audio';
    audio.controls = true;
    audio.src = url;
    bubble.appendChild(audio);
  }

  if (meta) {
    const m = document.createElement('div');
    m.className = 'gen-meta';
    m.textContent = meta;
    bubble.appendChild(m);
  }

  wrap.appendChild(bubble);
  els.messages.appendChild(wrap);
  scrollToBottom();
}

async function generateImage() {
  const prompt = els.message.value.trim();
  if (!prompt) { setGenStatus('Enter a prompt for image generation.', true); return; }
  const stats = startGenStats();
  let generationState = 'Completed';

  setGenStatus('🖼️ Generating image via Open Fantasia…');
  els.submit.disabled = true;
  addMessage('user', prompt);
  els.message.value = '';
  const selectedModel = els.model.value;
  try {
    const res = await fetch('/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: prompt, count: 1, model: selectedModel || null }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Generation failed (HTTP ' + res.status + ')');
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const saved = res.headers.get('X-Saved-Paths') || '';
    addMediaMessage('image', blob, url, saved ? 'Saved: ' + saved : '');
    setGenStatus('✅ Image generated.');
  } catch (err) {
    generationState = 'Failed';
    console.error(err);
    setGenStatus('❌ ' + err.message, true);
    addMessage('assistant', 'Error: ' + err.message);
  } finally {
    finishGenStats(stats, generationState);
    els.submit.disabled = false;
  }
}

async function generateVideo() {
  const prompt = els.message.value.trim();
  if (!prompt) { setGenStatus('Enter a prompt for video generation.', true); return; }
  const stats = startGenStats();
  let generationState = 'Completed';

  setGenStatus('🎬 Generating video via Open Fantasia… (this can take a few minutes)');
  els.submit.disabled = true;
  addMessage('user', prompt);
  els.message.value = '';
  const selectedModel = els.model.value;
  try {
    const res = await fetch('/video', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: prompt, model: selectedModel || null }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Video generation failed (HTTP ' + res.status + ')');
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const saved = res.headers.get('X-Saved-Paths') || '';
    addMediaMessage('video', blob, url, saved ? 'Saved: ' + saved : '');
    setGenStatus('✅ Video generated.');
  } catch (err) {
    generationState = 'Failed';
    console.error(err);
    setGenStatus('❌ ' + err.message, true);
    addMessage('assistant', 'Error: ' + err.message);
  } finally {
    finishGenStats(stats, generationState);
    els.submit.disabled = false;
  }
}

async function generateAudio() {
  const text = els.message.value.trim();
  if (!text) { setGenStatus('Enter text to synthesize speech.', true); return; }
  const stats = startGenStats();
  let generationState = 'Completed';

  setGenStatus('🔊 Synthesizing speech via Olly Voice…');
  els.submit.disabled = true;
  addMessage('user', text);
  els.message.value = '';
  const selectedModel = els.model.value;
  try {
    const res = await fetch('/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: text, model: selectedModel || null }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'TTS failed (HTTP ' + res.status + ')');
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    addMediaMessage('audio', blob, url, '');
    setGenStatus('✅ Audio generated.');
  } catch (err) {
    generationState = 'Failed';
    console.error(err);
    setGenStatus('❌ ' + err.message, true);
    addMessage('assistant', 'Error: ' + err.message);
  } finally {
    finishGenStats(stats, generationState);
    els.submit.disabled = false;
  }
}

function setMode(mode) {
  currentMode = mode;
  updateWelcome();
  document.querySelectorAll('.mode-tab').forEach((tab) => {
    tab.classList.toggle('active', tab.dataset.mode === mode);
  });
  const hint = document.getElementById('inputHint');
  const submit = els.submit;
  if (mode === 'image') {
    els.message.placeholder = 'Describe the image to generate… (Enter to generate)';
    submit.innerHTML = '<i class="fas fa-image"></i>';
    hint.textContent = 'Generates an image via Open Fantasia (:8765).';
  } else if (mode === 'video') {
    els.message.placeholder = 'Describe the video to generate… (Enter to generate)';
    submit.innerHTML = '<i class="fas fa-video"></i>';
    hint.textContent = 'Generates a short video via Open Fantasia (:8765). May take a few minutes.';
  } else if (mode === 'audio') {
    els.message.placeholder = 'Type text to speak… (Enter to synthesize)';
    submit.innerHTML = '<i class="fas fa-volume-up"></i>';
    hint.textContent = 'Synthesizes speech via Olly Voice (:8766).';
  } else {
    els.message.placeholder = 'Type your message here… (Enter to send, Shift+Enter for newline)';
    submit.innerHTML = '<i class="fas fa-paper-plane"></i>';
    hint.textContent = 'Responses stream in real time. Reasoning models show their thinking.';
  }
  setGenStatus('');
}

// ------------------------------------------------------------------
// Pull model (searchable Hub select + progress)
// ------------------------------------------------------------------
async function searchHub() {
  const q = document.getElementById('pullSearch').value.trim();
  const select = document.getElementById('hubSelect');
  if (!q) { select.style.display = 'none'; return; }
  // Show loading option
  select.innerHTML = '<option value="">Searching…</option>';
  select.style.display = 'block';
  try {
    const res = await fetch('/hub/search?q=' + encodeURIComponent(q) + '&limit=25');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    const models = data.models || [];
    select.innerHTML = '<option value="">Select a model to pull…</option>';
    if (models.length === 0) {
      select.innerHTML = '<option value="">No models found.</option>';
      return;
    }
    models.forEach((m) => {
      const opt = document.createElement('option');
      opt.value = m.id;
      const tag = m.modality || m.pipeline_tag || '';
      const dl = m.downloads != null ? ' · ' + (m.downloads / 1000).toFixed(0) + 'k' : '';
      opt.textContent = m.id + (tag ? ' (' + tag + ')' : '') + dl;
      select.appendChild(opt);
    });
  } catch (err) {
    select.innerHTML = '<option value="">Error: ' + escapeHtml(err.message) + '</option>';
  }
}

function setPullStatus(msg, isError) {
  const status = document.getElementById('pullStatus');
  status.style.display = 'block';
  status.textContent = msg || '';
  status.style.color = isError ? 'var(--danger)' : 'var(--text-muted)';
  if (!msg) status.style.display = 'none';
}

function setPullProgress(pct) {
  const wrap = document.getElementById('pullProgressWrap');
  const bar = document.getElementById('pullProgressBar');
  if (pct == null) { wrap.style.display = 'none'; bar.style.width = '0%'; return; }
  wrap.style.display = 'block';
  bar.style.width = Math.max(0, Math.min(100, pct)) + '%';
}

async function pullModel() {
  const select = document.getElementById('hubSelect');
  const model = select.value ? select.value.trim() : '';
  if (!model) {
    alert('Search the Hub and select a model to pull.');
    return;
  }
  setPullStatus('Starting pull of ' + model + '…');
  setPullProgress(0);
  document.getElementById('pullBtn').disabled = true;
  try {
    const res = await fetch('/pull', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: model, quantize: 'auto', init: false }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Pull failed (HTTP ' + res.status + ')');
    }
    const data = await res.json();
    const jobId = data.job_id;
    setPullStatus('Pulling… (job ' + jobId.slice(0, 8) + ')');

    // Poll job progress
    const poll = setInterval(async () => {
      try {
        const jres = await fetch('/jobs/' + jobId);
        if (!jres.ok) throw new Error('HTTP ' + jres.status);
        const job = await jres.json();
        if (job.status === 'succeeded') {
          clearInterval(poll);
          setPullProgress(100);
          setPullStatus('✅ Pulled ' + model);
          document.getElementById('pullBtn').disabled = false;
          select.value = '';
          setPullProgress(null);
          refreshModels();
        } else if (job.status === 'failed') {
          clearInterval(poll);
          setPullProgress(null);
          setPullStatus('❌ Failed: ' + (job.error || 'unknown error'), true);
          document.getElementById('pullBtn').disabled = false;
        } else {
          // progress: prefer explicit progress, else bytes/total
          let pct = job.progress;
          if (pct == null && job.total_bytes) {
            pct = (job.downloaded_bytes || 0) / job.total_bytes * 100;
          }
          if (pct != null) setPullProgress(Math.round(pct * 100));
          const dl = job.downloaded_bytes || 0;
          const gb = (dl / (1024 ** 3)).toFixed(2);
          const total = job.total_bytes ? ' / ' + (job.total_bytes / (1024 ** 3)).toFixed(2) + ' GB' : '';
          setPullStatus('Downloading… ' + gb + ' GB' + total);
        }
      } catch (e) {
        clearInterval(poll);
        setPullProgress(null);
        setPullStatus('Error polling job: ' + e.message, true);
        document.getElementById('pullBtn').disabled = false;
      }
    }, 1500);
  } catch (err) {
    setPullProgress(null);
    setPullStatus('❌ ' + err.message, true);
    document.getElementById('pullBtn').disabled = false;
  }
}

// ------------------------------------------------------------------
// Event wiring
// ------------------------------------------------------------------
function handleSubmit() {
  if (currentMode === 'image') { generateImage(); return; }
  if (currentMode === 'video') { generateVideo(); return; }
  if (currentMode === 'audio') { generateAudio(); return; }
  sendChat();
}

function init() {
  els.submit.addEventListener('click', handleSubmit);
  document.querySelectorAll('.welcome-suggestions button').forEach((button) => {
    button.addEventListener('click', () => {
      els.message.value = button.dataset.prompt;
      els.message.focus();
    });
  });

  els.message.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  });

  document.querySelectorAll('.mode-tab').forEach((tab) => {
    tab.addEventListener('click', () => setMode(tab.dataset.mode));
  });

  document.getElementById('refreshModels').addEventListener('click', refreshModels);
  document.getElementById('clearChat').addEventListener('click', () => {
    els.messages.innerHTML = '';
    updateWelcome();
    conversation = [];
    els.tokens.textContent = '—';
    els.tokPerSec.textContent = '—';
    els.genTime.textContent = '—';
    document.getElementById('genState').textContent = 'Waiting for a response';
  });
  document.getElementById('pullBtn').addEventListener('click', pullModel);
  document.getElementById('pullSearchBtn').addEventListener('click', searchHub);
  document.getElementById('pullSearch').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); searchHub(); }
  });
  document.getElementById('setupWizardBtn').addEventListener('click', () => {
    openSetupWizard();
    const modalEl = document.getElementById('setupWizardModal');
    if (window.bootstrap && bootstrap.Modal) {
      bootstrap.Modal.getOrCreateInstance(modalEl).show();
    } else {
      modalEl.style.display = 'block';
    }
  });
  els.stop.addEventListener('click', () => {
    if (abortController) abortController.abort();
  });
  els.model.addEventListener('change', updateModelMeta);

  refreshModels();
  setInterval(refreshHealth, 2000);
}

// Start
init();
