// ------------------------------------------------------------------
// Private AI Inference Server — chat UI logic
// ------------------------------------------------------------------

// State
let conversation = [];
let abortController = null;
let genStartTime = null;
let currentMode = 'chat'; // 'chat' | 'image' | 'video' | 'audio'
let paiEnabled = false;
let paiPending = null;
let nodeRefreshInFlight = false;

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

function renderIcons() {
  if (!window.lucide) {
    console.error('Lucide icons failed to load');
    return;
  }
  window.lucide.createIcons();
  document.querySelectorAll('svg.lucide[data-lucide]').forEach((icon) => icon.removeAttribute('data-lucide'));
}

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
  const picker = document.getElementById('stylePicker');
  if (!picker) return;
  const options = Array.from(picker.querySelectorAll('.style-option'));
  const validStyles = options.map((option) => option.dataset.style);
  let style = 'classic';
  try {
    const saved = localStorage.getItem('pai-ui-style');
    if (saved && validStyles.includes(saved)) style = saved;
  }
  catch (error) { console.warn('Style preference unavailable:', error); }
  function applyStyle() {
    document.documentElement.dataset.style = style;
    options.forEach((option) => {
      option.setAttribute('aria-checked', option.dataset.style === style ? 'true' : 'false');
    });
  }
  applyStyle();
  options.forEach((option) => {
    option.addEventListener('click', () => {
      style = option.dataset.style;
      applyStyle();
      picker.removeAttribute('open');
      try { localStorage.setItem('pai-ui-style', style); }
      catch (error) { console.warn('Could not save style preference:', error); }
    });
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
        revoke.className = 'ui-button ui-outline ui-button-sm ml-2';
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
      input.className = 'ui-input ui-input-sm';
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
      refreshNodes();
    } catch (error) { loginStatus.textContent = 'Sign in failed: ' + error.message; }
  });
  document.getElementById('adminLogout').addEventListener('click', async () => {
    try { await adminFetch('/auth/logout', { method: 'POST' }); window.dispatchEvent(new Event('pai-admin-logout')); keyOutput.textContent = ''; await loadAdmin(); refreshModels(); }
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
  const sidebar = document.getElementById('workspaceSidebar');
  const handle = document.getElementById('sidebarResize');
  if (!btn) return;
  let preferredWidth = 280;
  function updateToggle() {
    const collapsed = document.body.classList.contains('sidebar-collapsed');
    const label = (collapsed ? 'Expand' : 'Collapse') + ' workspace sidebar';
    btn.setAttribute('aria-expanded', String(!collapsed));
    btn.setAttribute('aria-label', label);
    btn.title = label;
  }
  function setWidth(value, save) {
    if (save) preferredWidth = Math.max(240, Math.min(480, Math.round(value)));
    const activity = document.getElementById('activityPanel');
    const activityWidth = !activity.hidden && window.innerWidth > 768 ? activity.getBoundingClientRect().width : 0;
    const max = Math.max(240, Math.min(480, Math.floor(window.innerWidth - activityWidth - 320)));
    const width = Math.min(max, preferredWidth);
    sidebar.style.setProperty('--sidebar-width', width + 'px');
    handle.setAttribute('aria-valuemax', String(max));
    handle.setAttribute('aria-valuenow', String(width));
    if (save) {
      try { localStorage.setItem('pai-sidebar-width', String(preferredWidth)); }
      catch (error) { console.warn('Could not save sidebar width:', error); }
    }
  }
  // Restore persisted state
  try {
    if (localStorage.getItem('pai-sidebar-collapsed') === '1') {
      document.body.classList.add('sidebar-collapsed');
    }
    const savedWidth = Number(localStorage.getItem('pai-sidebar-width'));
    if (savedWidth >= 240 && savedWidth <= 480) preferredWidth = savedWidth;
  } catch (error) { console.warn('Could not restore sidebar preferences:', error); }
  updateToggle();
  setWidth(preferredWidth, false);
  btn.addEventListener('click', () => {
    const collapsed = document.body.classList.toggle('sidebar-collapsed');
    updateToggle();
    try {
      localStorage.setItem('pai-sidebar-collapsed', collapsed ? '1' : '0');
    } catch (error) { console.warn('Could not save sidebar state:', error); }
  });
  handle.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    const startX = event.clientX;
    const startWidth = sidebar.getBoundingClientRect().width;
    document.body.classList.add('sidebar-resizing');
    handle.setPointerCapture(event.pointerId);
    function move(moveEvent) { setWidth(startWidth + moveEvent.clientX - startX, true); }
    function end() {
      document.body.classList.remove('sidebar-resizing');
      handle.removeEventListener('pointermove', move);
      handle.removeEventListener('pointerup', end);
      handle.removeEventListener('pointercancel', end);
      handle.removeEventListener('lostpointercapture', end);
    }
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', end);
    handle.addEventListener('pointercancel', end);
    handle.addEventListener('lostpointercapture', end);
  });
  handle.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      setWidth(sidebar.getBoundingClientRect().width + (event.key === 'ArrowLeft' ? -20 : 20), true);
    }
  });
  window.addEventListener('resize', () => setWidth(preferredWidth, false));
  ['activityToggle', 'activityClose'].forEach((id) => {
    document.getElementById(id).addEventListener('click', () => {
      requestAnimationFrame(() => setWidth(preferredWidth, false));
    });
  });
  requestAnimationFrame(() => setWidth(preferredWidth, false));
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
    if (open) refreshNodes();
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

(function () {
  const grids = [document.getElementById('leftWidgetGrid'), document.getElementById('rightWidgetGrid')];
  const widgets = Array.from(document.querySelectorAll('.dashboard-widget'));
  const announcement = document.getElementById('widgetAnnouncement');
  const storageKey = 'pai-widget-layout-v1';

  function save() {
    const layout = grids.map((grid) => Array.from(grid.children).map((widget) => ({
      id: widget.dataset.widget, pinned: widget.dataset.pinned === 'true',
    })));
    try { localStorage.setItem(storageKey, JSON.stringify(layout)); }
    catch (error) { console.warn('Could not save widget layout:', error); }
  }
  function setPinned(widget, pinned) {
    widget.dataset.pinned = String(pinned);
    const button = widget.querySelector('.widget-pin');
    button.setAttribute('aria-pressed', String(pinned));
    button.setAttribute('aria-label', (pinned ? 'Unpin ' : 'Pin ') + widget.dataset.title);
    button.title = pinned ? 'Unpin to move this widget' : 'Pin this widget in place';
  }
  function move(widget, targetGrid, before) {
    if (widget.dataset.pinned === 'true') {
      announcement.textContent = widget.dataset.title + ' is pinned. Unpin it before moving.';
      return;
    }
    if (!grids.includes(targetGrid) || before === widget) return;
    targetGrid.insertBefore(widget, before || null);
    if (targetGrid === grids[1] && document.getElementById('activityPanel').hidden)
      document.getElementById('activityToggle').click();
    if (targetGrid === grids[0]) {
      if (window.matchMedia('(max-width: 768px)').matches) {
        if (!document.getElementById('activityPanel').hidden) document.getElementById('activityClose').click();
        if (!document.body.classList.contains('mobile-sidebar-open')) document.getElementById('mobileSidebarToggle').click();
      } else if (document.body.classList.contains('sidebar-collapsed')) {
        document.getElementById('sidebarToggleBtn').click();
      }
    }
    announcement.textContent = widget.dataset.title + ' moved to ' +
      (targetGrid === grids[0] ? 'workspace' : 'overview') + '.';
    save();
    if (widget.dataset.widget === 'nodes') refreshNodes();
  }
  function moveBy(widget, direction) {
    const grid = widget.parentElement;
    if (direction === 'left' || direction === 'right') {
      const target = grids[direction === 'left' ? 0 : 1];
      if (target !== grid) move(widget, target, null);
    } else if (direction === 'up' && widget.previousElementSibling) {
      move(widget, grid, widget.previousElementSibling);
    } else if (direction === 'down' && widget.nextElementSibling) {
      move(widget, grid, widget.nextElementSibling.nextElementSibling);
    }
  }

  widgets.forEach((widget) => {
    const tools = document.createElement('div');
    tools.className = 'widget-tools';
    const handle = document.createElement('button');
    handle.type = 'button';
    handle.className = 'widget-handle';
    handle.setAttribute('aria-label', 'Move ' + widget.dataset.title + ' with arrow keys, drag, or swipe');
    handle.title = 'Drag, swipe, or use arrow keys to move';
    handle.setAttribute('aria-keyshortcuts', 'ArrowUp ArrowDown ArrowLeft ArrowRight');
    handle.innerHTML = '<i data-lucide="grip" aria-hidden="true"></i>';
    const pin = document.createElement('button');
    pin.type = 'button';
    pin.className = 'widget-pin';
    pin.innerHTML = '<i data-lucide="pin" aria-hidden="true"></i>';
    tools.append(handle, pin);
    widget.prepend(tools);
    setPinned(widget, false);
    pin.addEventListener('click', () => {
      const pinned = widget.dataset.pinned !== 'true';
      setPinned(widget, pinned);
      announcement.textContent = widget.dataset.title + (pinned ? ' pinned.' : ' unpinned.');
      save();
    });
    handle.addEventListener('keydown', (event) => {
      const direction = { ArrowUp: 'up', ArrowDown: 'down', ArrowLeft: 'left', ArrowRight: 'right' }[event.key];
      if (direction) { event.preventDefault(); moveBy(widget, direction); handle.focus(); }
    });
    let pointerStart = null;
    handle.addEventListener('pointerdown', (event) => {
      if (event.button !== 0 || widget.dataset.pinned === 'true') return;
      pointerStart = { x: event.clientX, y: event.clientY, type: event.pointerType, id: event.pointerId };
      handle.setPointerCapture(event.pointerId);
    });
    handle.addEventListener('pointermove', (event) => {
      if (!pointerStart || event.pointerId !== pointerStart.id) return;
      if (Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y) < 8) return;
      widget.classList.add('dragging');
      const target = document.elementFromPoint(event.clientX, event.clientY);
      const grid = target && target.closest('.widget-grid');
      grids.forEach((entry) => entry.classList.toggle('drop-target', entry === grid));
    });
    function finishPointer(event, cancelled) {
      if (!pointerStart || event.pointerId !== pointerStart.id) return;
      const start = pointerStart;
      pointerStart = null;
      widget.classList.remove('dragging');
      grids.forEach((grid) => grid.classList.remove('drop-target'));
      if (handle.hasPointerCapture(event.pointerId)) handle.releasePointerCapture(event.pointerId);
      if (cancelled) return;
      const dx = event.clientX - start.x;
      const dy = event.clientY - start.y;
      if (Math.max(Math.abs(dx), Math.abs(dy)) < 8) return;
      const target = document.elementFromPoint(event.clientX, event.clientY);
      const grid = target && target.closest('.widget-grid');
      const targetWidget = target && target.closest('.dashboard-widget');
      if (grid && grids.includes(grid) && targetWidget !== widget) {
        let before = targetWidget && targetWidget.parentElement === grid ? targetWidget : null;
        if (before && event.clientY > before.getBoundingClientRect().top + before.offsetHeight / 2)
          before = before.nextElementSibling;
        move(widget, grid, before);
      } else if (start.type === 'touch' && Math.max(Math.abs(dx), Math.abs(dy)) >= 40) {
        moveBy(widget, Math.abs(dx) > Math.abs(dy) ? (dx < 0 ? 'left' : 'right') : (dy < 0 ? 'up' : 'down'));
      }
    }
    handle.addEventListener('pointerup', (event) => finishPointer(event, false));
    handle.addEventListener('pointercancel', (event) => finishPointer(event, true));
    handle.addEventListener('lostpointercapture', (event) => {
      if (pointerStart && event.pointerId === pointerStart.id) finishPointer(event, true);
    });
  });
  try {
    const stored = JSON.parse(localStorage.getItem(storageKey) || 'null');
    if (Array.isArray(stored) && stored.length === 2 && stored.every(Array.isArray)) {
      const seen = new Set();
      stored.forEach((items, index) => items.forEach((item) => {
        const widget = widgets.find((entry) => entry.dataset.widget === item.id);
        if (widget && !seen.has(item.id)) {
          grids[index].appendChild(widget);
          setPinned(widget, item.pinned === true);
          seen.add(item.id);
        }
      }));
    }
  } catch (error) { console.warn('Could not restore widget layout:', error); }
  renderIcons();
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
  const serverLogs = document.getElementById('monitorServerLogs');
  const signIn = document.getElementById('monitorSignIn');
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
  let logGeneration = 0;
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
    const generation = logGeneration;
    try {
      const requests = [fetch('/monitor/resources')];
      if (live.checked) requests.push(fetch('/auth/requests'), fetch('/monitor/logs'));
      const responses = await Promise.all(requests);
      if (panel.hidden || generation !== logGeneration) return;
      if (responses.some((response) => response.status === 401)) {
        signIn.hidden = false;
        throw new Error('Sign in through Settings to view monitoring.');
      }
      signIn.hidden = true;
      if (!responses[0].ok || (responses[1] && !responses[1].ok)) throw new Error('Monitor request failed');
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
      if (live.checked && responses[2]) {
        if (!responses[2].ok) {
          serverLogs.textContent = 'Server log unavailable (HTTP ' + responses[2].status + ').';
        } else {
          const tail = await responses[2].json();
          if (panel.hidden || generation !== logGeneration) return;
          const follow = serverLogs.scrollHeight - serverLogs.scrollTop - serverLogs.clientHeight < 24;
          serverLogs.textContent = (tail.truncated ? '[Earlier log output omitted]\n' : '') + (tail.text || 'No server log entries yet.');
          if (follow) serverLogs.scrollTop = serverLogs.scrollHeight;
        }
      }
    } catch (error) {
      if (panel.hidden || generation !== logGeneration) return;
      gpu.textContent = 'Monitor unavailable: ' + error.message;
      serverLogs.textContent = 'Server log unavailable: ' + error.message;
      renderChart(null);
    } finally {
      if (generation === logGeneration) refreshing = false;
    }
  }

  async function open() {
    const opening = ++generation;
    panel.hidden = false;
    toggle.setAttribute('aria-expanded', 'true');
    signIn.hidden = true;
    serverLogs.textContent = 'Loading…';
    await refresh();
    if (panel.hidden || opening !== generation) return;
    timer = setInterval(refresh, 2000);
    try {
      const response = await fetch('/models');
      if (!response.ok) throw new Error('Model list request failed');
      models = (await response.json()).models || [];
      if (!panel.hidden && opening === generation) renderFit();
    } catch (error) {
      if (!panel.hidden && opening === generation) fit.textContent = 'Model list unavailable: ' + error.message;
    }
  }
  function close() {
    generation++;
    panel.hidden = true;
    toggle.setAttribute('aria-expanded', 'false');
    setExpanded(false);
    renderChart(null);
    clearInterval(timer);
    timer = null;
    logGeneration++;
    refreshing = false;
    serverLogs.textContent = '';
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
  window.addEventListener('pai-admin-logout', () => {
    logGeneration++;
    refreshing = false;
    serverLogs.textContent = '';
  });
  signIn.addEventListener('click', () => {
    close();
    if (document.getElementById('settingsPanel').hidden) document.getElementById('settingsToggle').click();
  });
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
  els.status.className = health.status === 'healthy' ? 'status-badge status-success' : 'status-badge status-neutral';
}

async function refreshNodes() {
  const map = document.getElementById('networkMap');
  if (document.hidden || !map.getClientRects().length || nodeRefreshInFlight) return;
  nodeRefreshInFlight = true;
  map.replaceChildren();
  map.classList.remove('has-peers');
  const local = document.createElement('div');
  local.className = 'node-item';
  local.textContent = 'This server · local';
  map.appendChild(local);
  try {
    const response = await fetch('/network/nodes');
    if (response.status === 401) throw new Error('Sign in through Settings to view configured peers.');
    if (!response.ok) {
      const body = await response.json();
      throw new Error(body.detail || 'Node status request failed: ' + response.status);
    }
    const result = await response.json();
    if (!result.nodes.length) {
      map.replaceChildren();
      map.appendChild(buildEmptyState('network', 'No peers configured. Add local IP URLs in Settings.'));
    }
    if (result.nodes.length) map.classList.add('has-peers');
    result.nodes.forEach((node) => {
      const row = document.createElement('div');
      row.className = 'node-item node-branch';
      const name = document.createElement('span');
      name.textContent = node.url;
      const state = document.createElement('span');
      state.textContent = node.status;
      row.append(name, state);
      map.appendChild(row);
    });
  } catch (error) {
    const message = document.createElement('div');
    message.className = 'status-detail';
    message.textContent = error.message;
    map.appendChild(message);
  } finally {
    nodeRefreshInFlight = false;
  }
}

async function refreshHealth() {
  if (document.hidden) return;
  try {
    const response = await fetch('/health');
    if (!response.ok) throw new Error('Health request failed: ' + response.status);
    renderHealth(await response.json());
  } catch (error) {
    els.status.textContent = 'Health unavailable';
    els.status.className = 'status-badge status-danger';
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
    modelCatalogueData = models;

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
    const imageModels = document.getElementById('text3dImageModels');
    imageModels.replaceChildren();
    const imageModelNames = new Set();
    groups.imagegen.forEach((model) => {
      if (!model.model || imageModelNames.has(model.model)) return;
      imageModelNames.add(model.model);
      const option = document.createElement('option');
      option.value = model.model;
      imageModels.appendChild(option);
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
        const sceneScore = m['3d_score'];
        opt.text = m.name + (sceneScore == null ? '' : ' · 3D ' + sceneScore + '/10');
        // All modalities are selectable — the active mode (Chat/Image/Audio)
        // determines how the selected model is used. Image/voice models route
        // to the sibling servers in Image/Audio mode.
        og.appendChild(opt);
      });
      els.model.appendChild(og);
    });

    if (prev) els.model.value = prev;
    modelPickerSelected = els.model.value || '';
    renderModelPicker();
    renderContextPanel();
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
    els.status.className = 'status-badge status-danger';
  }
}

// ------------------------------------------------------------------
// Sibling services panel + setup wizard (Level 2 & 3)
// ------------------------------------------------------------------
const SERVICE_LABELS = {
  imagegen: { name: 'Open Fantasia', port: 8765, icon: 'image' },
  video: { name: 'Open Fantasia', port: 8765, icon: 'video' },
  voice: { name: 'Olly Voice', port: 8766, icon: 'mic' },
};

function renderServices(services) {
  const panel = document.getElementById('servicesPanel');
  if (!panel) return;
  const keys = Object.keys(services || {});
  if (keys.length === 0) {
    panel.innerHTML = '<div class="text-sm" style="color:var(--text-muted)">No sibling services configured.</div>';
    return;
  }
  let html = '';
  keys.forEach((key) => {
    const svc = services[key];
    const label = SERVICE_LABELS[key] || { name: svc.service || key, icon: 'box' };
    const available = svc.available;
    const badge = available
      ? '<span class="status-badge status-success">available</span>'
      : '<span class="status-badge status-warning text-slate-900">install</span>';
    html +=
      '<div class="svc">' +
      '<span class="svc-name"><i data-lucide="' + label.icon + '" class="mr-1" aria-hidden="true"></i>' + (label.name || svc.service) + '</span>' +
      badge +
      '</div>';
    if (!available && svc.install) {
      html +=
        '<div class="flex items-center gap-2 mt-1">' +
        '<code style="font-size:0.65rem; flex:1; word-break:break-all;">' + escapeHtml(svc.install) + '</code>' +
        '<button class="svc-install-btn" aria-label="Copy install command" data-copy="' + escapeHtml(svc.install) + '"><i data-lucide="copy" aria-hidden="true"></i></button>' +
        '</div>';
    }
  });
  panel.innerHTML = html;
  renderIcons();
  // Wire copy buttons
  panel.querySelectorAll('.svc-install-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      navigator.clipboard.writeText(btn.dataset.copy);
      const orig = btn.innerHTML;
      btn.innerHTML = '<i data-lucide="check" aria-hidden="true"></i>';
      renderIcons();
      setTimeout(() => { btn.innerHTML = orig; }, 1200);
    });
  });
}

async function openSetupWizard() {
  const body = document.getElementById('setupWizardBody');
  body.innerHTML = '<div class="text-sm" style="color:var(--text-muted)">Loading…</div>';
  try {
    const res = await fetch('/services');
    const services = await res.json();
    const keys = Object.keys(services || {});
    if (keys.length === 0) {
      body.innerHTML = '<div class="text-sm" style="color:var(--text-muted)">No sibling services configured.</div>';
      return;
    }
    let html = '<div class="text-sm mb-2" style="color:var(--text-muted)">' +
      'This server is the text/vision brain. Image generation and voice are handled by sibling servers. ' +
      'Install and start them below.</div>';
    keys.forEach((key) => {
      const svc = services[key];
      const label = SERVICE_LABELS[key] || { name: svc.service || key, icon: 'box' };
      const available = svc.available;
      const badge = available
        ? '<span class="status-badge status-success">running</span>'
        : '<span class="status-badge status-warning text-slate-900">not running</span>';
      html +=
        '<div class="wizard-svc">' +
        '<div class="flex items-center justify-between">' +
        '<span class="svc-name"><i data-lucide="' + label.icon + '" class="mr-1" aria-hidden="true"></i>' + (label.name || svc.service) + '</span>' +
        badge +
        '</div>' +
        '<div class="text-sm mt-1" style="color:var(--text-muted)">' + (svc.url || '') + '</div>' +
        (svc.install
          ? '<code>' + escapeHtml(svc.install) +
            ' <button class="svc-install-btn" aria-label="Copy install command" data-copy="' + escapeHtml(svc.install) + '"><i data-lucide="copy" aria-hidden="true"></i></button></code>'
          : '') +
        '</div>';
    });
    body.innerHTML = html;
    renderIcons();
    body.querySelectorAll('.svc-install-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        navigator.clipboard.writeText(btn.dataset.copy);
        const orig = btn.innerHTML;
        btn.innerHTML = '<i data-lucide="check" aria-hidden="true"></i>';
        renderIcons();
        setTimeout(() => { btn.innerHTML = orig; }, 1200);
      });
    });
  } catch (err) {
    body.innerHTML = '<div class="text-sm" style="color:var(--danger)">Failed to load services: ' + escapeHtml(err.message) + '</div>';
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
  wrap.className = 'msg' + (role === 'user' ? 'user' : 'assistant');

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
    copyBtn.innerHTML = '<i data-lucide="copy" aria-hidden="true"></i> Copy';
    copyBtn.addEventListener('click', () => {
      navigator.clipboard.writeText(content);
      copyBtn.innerHTML = '<i data-lucide="check" aria-hidden="true"></i> Copied';
      renderIcons();
      setTimeout(() => {
        copyBtn.innerHTML = '<i data-lucide="copy" aria-hidden="true"></i> Copy';
        renderIcons();
      }, 1500);
    });
    wrap.appendChild(copyBtn);
  }

  els.messages.appendChild(wrap);
  renderIcons();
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
const generationOptionsKey = 'pai-generation-options-v1';

function generationOptions() {
  const maxTokens = document.getElementById('generationMaxTokens');
  const temperature = document.getElementById('generationTemperature');
  if (!maxTokens.validity.valid || !temperature.validity.valid) {
    throw new Error('Use a positive whole-number token limit and a temperature from 0 to 2.');
  }
  const options = {};
  if (maxTokens.value !== '') options.num_predict = Number(maxTokens.value);
  if (temperature.value !== '') options.temperature = Number(temperature.value);
  return options;
}

function setupGenerationOptions() {
  const maxTokens = document.getElementById('generationMaxTokens');
  const temperature = document.getElementById('generationTemperature');
  const systemPrompt = document.getElementById('systemPrompt');
  const error = document.getElementById('generationOptionsError');
  try {
    const saved = JSON.parse(localStorage.getItem(generationOptionsKey) || '{}');
    if (typeof saved.maxTokens === 'string') maxTokens.value = saved.maxTokens;
    if (typeof saved.temperature === 'string') temperature.value = saved.temperature;
    if (typeof saved.systemPrompt === 'string') systemPrompt.value = saved.systemPrompt;
  } catch (exc) { console.warn('Could not restore generation controls:', exc); }
  function save() {
    try {
      generationOptions();
      error.textContent = '';
      localStorage.setItem(generationOptionsKey, JSON.stringify({
        maxTokens: maxTokens.value, temperature: temperature.value,
        systemPrompt: systemPrompt.value,
      }));
    } catch (exc) {
      error.textContent = exc.message;
      console.warn('Could not save generation controls:', exc);
    }
  }
  maxTokens.addEventListener('input', save);
  temperature.addEventListener('input', save);
  systemPrompt.addEventListener('input', () => { save(); renderContextPanel(); });
}

function systemPromptValue() {
  const el = document.getElementById('systemPrompt');
  const text = el ? el.value.trim() : '';
  return text || 'You are a helpful assistant.';
}

function renderContextPanel() {
  const container = document.getElementById('contextMessages');
  if (!container) return;
  const messages = [
    { role: 'system', content: systemPromptValue() },
    ...conversation,
  ];
  const totalChars = messages.reduce((sum, m) => sum + m.content.length, 0);
  document.getElementById('contextCount').textContent = String(messages.length);
  document.getElementById('contextChars').textContent =
    messages.length + ' messages · ~' + totalChars.toLocaleString() + ' chars';
  document.getElementById('contextModelBadge').textContent = els.model.value || 'no model';
  container.replaceChildren();
  messages.forEach((m) => {
    const item = document.createElement('div');
    item.className = 'context-msg';
    const role = document.createElement('span');
    role.className = 'context-role role-' + m.role;
    role.textContent = m.role;
    const chars = document.createElement('span');
    chars.className = 'context-chars';
    chars.textContent = m.content.length + ' chars';
    const text = document.createElement('div');
    text.className = 'context-text';
    text.textContent = m.content;
    item.appendChild(role);
    item.appendChild(chars);
    item.appendChild(text);
    container.appendChild(item);
  });
}

async function copyContextJson() {
  const payload = {
    model: els.model.value || null,
    messages: [
      { role: 'system', content: systemPromptValue() },
      ...conversation,
    ],
  };
  const button = document.getElementById('contextCopyBtn');
  try {
    await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
    button.textContent = 'Copied!';
  } catch (exc) {
    button.textContent = 'Copy failed';
  }
  setTimeout(() => { button.textContent = 'Copy JSON'; }, 1500);
}

function buildPayload(options, route = null) {
  const selectedModel = els.model.value;
  const scene = route === 'scene' || (!route && currentMode === 'scene');
  const stream = !scene && els.stream.checked;
  return {
    model: selectedModel,
    stream: stream,
    ...(scene ? { scene_3d: true } : {}),
    ...(Object.keys(options).length ? { options } : {}),
    messages: [
      { role: 'system', content: systemPromptValue() },
      ...conversation,
    ],
  };
}

async function sendChat(route = null) {
  const text = els.message.value.trim();
  if (!text) return;
  if (!els.model.value) {
    alert('Please select a model first.');
    return;
  }

  let options;
  try {
    options = generationOptions();
    document.getElementById('generationOptionsError').textContent = '';
  } catch (error) {
    document.getElementById('generationOptionsError').textContent = error.message;
    return;
  }
  const userMessage = { role: 'user', content: text };
  conversation.push(userMessage);
  renderContextPanel();
  addMessage('user', text);
  els.message.value = '';
  addWritingIndicator();
  els.stop.disabled = false;
  let evalCount = null;
  let evalDurationNs = 0;
  let generationState = 'Completed';
  const stats = startGenStats(() => [evalCount, evalDurationNs]);
  const startedAt = stats.startedAt;

  const payload = buildPayload(options, route);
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
      renderContextPanel();
      setGenStats(startedAt, evalCount, evalDurationNs);
    } else {
      // Non-streaming
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: abortController.signal,
      });
      if (!res.ok) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(detail.detail || 'HTTP ' + res.status);
      }
      const data = await res.json();
      fullText = (data.message && data.message.content) || '';
      evalCount = data.eval_count ?? null;
      evalDurationNs = data.eval_duration ?? 0;
      addMessage('assistant', fullText, '⚡ ' + (evalCount ?? '—') + ' tokens');
      if (payload.scene_3d) {
        const asset = (data.assets || []).find((item) =>
          item.format === 'glb' && item.encoding === 'base64');
        if (!asset || typeof asset.data !== 'string') throw new Error('Server response did not contain a GLB asset.');
        threeViewerModule = await import('/static/three-viewer.js?v=3');
        await add3DMessage(threeViewerModule.assetToBlob(asset), 'Generated 3D scene');
      }
      conversation.push({ role: 'assistant', content: fullText });
      renderContextPanel();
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
  copyBtn.innerHTML = '<i data-lucide="copy" aria-hidden="true"></i> Copy';
  copyBtn.addEventListener('click', () => {
    navigator.clipboard.writeText(text);
    copyBtn.innerHTML = '<i data-lucide="check" aria-hidden="true"></i> Copied';
    renderIcons();
    setTimeout(() => {
      copyBtn.innerHTML = '<i data-lucide="copy" aria-hidden="true"></i> Copy';
      renderIcons();
    }, 1500);
  });
  wrap.appendChild(copyBtn);
  renderIcons();
}

// ------------------------------------------------------------------
// Media generation (image / audio) — Level 2 sibling routing
// ------------------------------------------------------------------
let threeViewerModule;
const modelUrls = new Set();

async function add3DMessage(blob, label) {
  const wrap = document.createElement('div');
  wrap.className = 'msg assistant model-viewer-message';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  const title = document.createElement('div');
  title.textContent = label;
  const viewer = document.createElement('div');
  viewer.className = 'model-viewer';
  const status = document.createElement('div');
  status.className = 'gen-meta';
  status.setAttribute('role', 'status');
  status.textContent = 'Loading 3D asset…';
  bubble.append(title, viewer, status);
  wrap.appendChild(bubble);
  els.messages.appendChild(wrap);
  updateWelcome();
  scrollToBottom();
  try {
    threeViewerModule = await import('/static/three-viewer.js?v=3');
    await threeViewerModule.renderGlb(viewer, blob);
    if (!wrap.isConnected) return false;
    status.textContent = 'Drag to rotate · scroll or pinch to zoom';
    const actions = document.createElement('div');
    actions.className = 'model-viewer-actions';
    const download = document.createElement('a');
    const url = URL.createObjectURL(blob);
    modelUrls.add(url);
    download.href = url;
    download.download = 'model.glb';
    download.textContent = 'Download GLB';
    actions.appendChild(download);
    threeViewerModule.add3mfDownload(actions, blob, status);
    bubble.appendChild(actions);
    return true;
  } catch (error) {
    console.error('Unable to render 3D asset:', error);
    status.textContent = 'Could not render 3D asset: ' + error.message;
    return false;
  }
}

async function show3DSample() {
  const button = document.getElementById('sample3d');
  button.disabled = true;
  try {
    threeViewerModule = await import('/static/three-viewer.js?v=3');
    const blob = await threeViewerModule.createSampleGlb();
    await add3DMessage(blob, '3D sample · not model-generated');
  } catch (error) {
    console.error('Unable to create 3D sample:', error);
    setGenStatus('Unable to create 3D sample: ' + error.message, true);
  } finally {
    button.disabled = false;
  }
}

let sceneEvaluationSnapshot = '';
let sceneEvaluationLoading = false;
async function refreshSceneEvaluations() {
  if (sceneEvaluationLoading || document.hidden) return;
  const results = document.getElementById('sceneEvaluations');
  const leaderboard = document.getElementById('sceneLeaderboard');
  if (results.contains(document.activeElement) || leaderboard.contains(document.activeElement)) return;
  sceneEvaluationLoading = true;
  try {
    const response = await fetch('/scene-evaluations');
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const data = await response.json();
    const snapshot = JSON.stringify(data);
    if (snapshot === sceneEvaluationSnapshot) return;
    if (results.contains(document.activeElement) || leaderboard.contains(document.activeElement)) return;
    sceneEvaluationSnapshot = snapshot;
    const leaderboardScroll = leaderboard.scrollTop;
    const resultsScroll = results.scrollTop;
    const openErrors = new Set(Array.from(results.querySelectorAll('.scene-evaluation-error[open]'),
      (detail) => detail.dataset.evaluationId));
    leaderboard.replaceChildren();
    if (!data.leaderboard.length) {
      leaderboard.replaceChildren();
      leaderboard.appendChild(buildEmptyState('trophy', 'No evaluated models yet. Run a 3D evaluation to build the leaderboard.'));
    }
    for (const entry of data.leaderboard) {
      const line = document.createElement('div');
      line.className = 'scene-rank';
      const name = document.createElement('span');
      name.className = 'scene-rank-name';
      name.title = entry.model;
      name.textContent = entry.model.split(/[\\/]/).pop();
      const score = document.createElement('span');
      score.className = 'scene-rank-score';
      score.textContent = (entry.score == null ? '—' : entry.score + '/10') + ' · ' + entry.likes + ' ♥';
      score.setAttribute('aria-label', (entry.score == null ? 'Unscored' : entry.score + ' out of 10') +
        ', ' + entry.likes + ' likes');
      line.append(name, score);
      leaderboard.appendChild(line);
    }
    leaderboard.scrollTop = leaderboardScroll;
    results.replaceChildren();
    if (!data.evaluations.length) {
      results.replaceChildren();
      results.appendChild(buildEmptyState('clipboard-list', 'No evaluation results yet.'));
    }
    for (const item of data.evaluations) {
      const card = document.createElement('div');
      card.className = 'model-meta scene-evaluation';
      const title = document.createElement('strong');
      title.textContent = item.model;
      const status = document.createElement('div');
      status.textContent = item.status;
      const prompt = document.createElement('div');
      prompt.className = 'scene-evaluation-prompt';
      prompt.textContent = item.prompt;
      card.append(title, status, prompt);
      if (item.error) {
        const detail = document.createElement('details');
        detail.className = 'scene-evaluation-error';
        detail.dataset.evaluationId = item.id;
        detail.open = openErrors.has(item.id);
        const summary = document.createElement('summary');
        summary.textContent = 'View error details';
        const error = document.createElement('pre');
        error.textContent = item.error;
        detail.append(summary, error);
        card.appendChild(detail);
      }
      if (item.status === 'succeeded') {
        const actions = document.createElement('div');
        actions.className = 'scene-evaluation-actions';
        const preview = document.createElement('button');
        preview.className = 'ui-button ui-outline ui-button-sm';
        preview.type = 'button';
        preview.textContent = 'View in chat';
        preview.addEventListener('click', async () => {
          preview.disabled = true;
          try {
            const asset = await fetch('/scene-evaluations/' + encodeURIComponent(item.id) + '/asset');
            if (!asset.ok) throw new Error('HTTP ' + asset.status);
            await add3DMessage(await asset.blob(), 'Evaluation · ' + item.model);
          } catch (error) {
            status.textContent = 'Preview failed: ' + error.message;
          } finally { preview.disabled = false; }
        });
        const like = document.createElement('button');
        like.className = 'ui-button ui-outline ui-button-sm';
        like.type = 'button';
        like.textContent = item.liked ? 'Unlike' : 'Like';
        like.setAttribute('aria-pressed', String(Boolean(item.liked)));
        like.addEventListener('click', async () => {
          like.disabled = true;
          try {
            const response = await fetch('/scene-evaluations/' + encodeURIComponent(item.id) + '/like', {
              method: 'PUT', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ liked: !item.liked }),
            });
            if (!response.ok) throw new Error('HTTP ' + response.status);
            const updated = await response.json();
            item.liked = updated.liked;
            like.textContent = item.liked ? 'Unlike' : 'Like';
            like.setAttribute('aria-pressed', String(Boolean(item.liked)));
            sceneEvaluationSnapshot = '';
          } catch (error) {
            status.textContent = 'Like failed: ' + error.message;
          } finally { like.disabled = false; }
        });
        actions.append(preview, like);
        card.appendChild(actions);
      }
      results.appendChild(card);
    }
    results.scrollTop = resultsScroll;
  } catch (error) {
    results.textContent = 'Unable to load 3D evaluations: ' + error.message;
    sceneEvaluationSnapshot = '';
  } finally { sceneEvaluationLoading = false; }
}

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

async function generateImage(routed = false) {
  const prompt = els.message.value.trim();
  if (!prompt) { setGenStatus('Enter a prompt for image generation.', true); return; }
  const stats = startGenStats();
  let generationState = 'Completed';

  setGenStatus('🖼️ Generating image via Open Fantasia…');
  els.submit.disabled = true;
  addMessage('user', prompt);
  els.message.value = '';
  const selectedModel = routed ? null : els.model.value;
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

async function generateVideo(routed = false) {
  const prompt = els.message.value.trim();
  if (!prompt) { setGenStatus('Enter a prompt for video generation.', true); return; }
  const stats = startGenStats();
  let generationState = 'Completed';

  setGenStatus('🎬 Generating video via Open Fantasia… (this can take a few minutes)');
  els.submit.disabled = true;
  addMessage('user', prompt);
  els.message.value = '';
  const selectedModel = routed ? null : els.model.value;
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

async function generateAudio(routed = false) {
  const text = els.message.value.trim();
  if (!text) { setGenStatus('Enter text to synthesize speech.', true); return; }
  const stats = startGenStats();
  let generationState = 'Completed';

  setGenStatus('🔊 Synthesizing speech via Olly Voice…');
  els.submit.disabled = true;
  addMessage('user', text);
  els.message.value = '';
  const selectedModel = routed ? null : els.model.value;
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

async function generateImage3D() {
  const file = document.getElementById('image3dInput').files[0];
  if (!file) { setGenStatus('Choose an image to convert.', true); return; }
  if (file.size > 8 * 1024 * 1024) { setGenStatus('Image exceeds the 8 MiB limit.', true); return; }
  const stats = startGenStats();
  let state = 'Completed';
  els.submit.disabled = true;
  setGenStatus('Queued or generating a 3D model from ' + file.name + '…');
  try {
    const response = await fetch('/image-to-3d', {
      method: 'POST', headers: { 'Content-Type': file.type }, body: file,
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || 'HTTP ' + response.status);
    }
    const data = await response.json();
    const asset = (data.assets || []).find((item) => item.format === 'glb' && item.encoding === 'base64');
    if (!asset || typeof asset.data !== 'string') throw new Error('Server response did not contain a GLB asset.');
    threeViewerModule = await import('/static/three-viewer.js?v=3');
    await add3DMessage(threeViewerModule.assetToBlob(asset), 'TripoSR · ' + file.name);
    setGenStatus('3D model generated and saved.');
  } catch (error) {
    state = 'Failed';
    console.error('Image-to-3D failed:', error);
    setGenStatus('Image-to-3D failed: ' + error.message, true);
    if (paiEnabled) addMessage('assistant', 'Image-to-3D failed: ' + error.message);
  } finally {
    finishGenStats(stats, state);
    els.submit.disabled = false;
  }
}

async function generateText3D() {
  const prompt = els.message.value.trim();
  if (!prompt) { setGenStatus('Enter a prompt for text-to-3D generation.', true); return; }
  const imageModel = document.getElementById('text3dImageModel').value.trim();
  const stats = startGenStats();
  let state = 'Completed';
  els.submit.disabled = true;
  addMessage('user', prompt);
  els.message.value = '';
  setGenStatus('Queued or generating an image, then converting it to 3D…');
  try {
    const response = await fetch('/text-to-3d', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, ...(imageModel ? { image_options: { model: imageModel } } : {}) }),
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(typeof error.detail === 'string' ? error.detail : 'Pipeline failed (HTTP ' + response.status + ')');
    }
    const data = await response.json();
    const image = data.image;
    if (!image || image.encoding !== 'base64' || typeof image.data !== 'string' ||
        !['image/png', 'image/jpeg', 'image/webp'].includes(image.mime_type)) {
      throw new Error('Server response did not contain a supported image.');
    }
    const asset = (data.assets || []).find((item) => item.format === 'glb' && item.encoding === 'base64');
    if (!asset) throw new Error('Server response did not contain a GLB asset.');
    threeViewerModule = await import('/static/three-viewer.js?v=3');
    const modelBlob = threeViewerModule.assetToBlob(asset);
    const imageBytes = Uint8Array.from(atob(image.data), (char) => char.charCodeAt(0));
    const imageBlob = new Blob([imageBytes], { type: image.mime_type });
    const imageUrl = URL.createObjectURL(imageBlob);
    modelUrls.add(imageUrl);
    addMediaMessage('image', imageBlob, imageUrl, 'Generated image · Open Fantasia');
    if (!await add3DMessage(modelBlob, 'Generated 3D model · TripoSR')) {
      throw new Error('The 3D model was generated but could not be displayed.');
    }
    setGenStatus('Image and 3D model generated; the 3D model was saved.');
  } catch (error) {
    state = 'Failed';
    console.error('Text-to-3D failed:', error);
    setGenStatus('Text-to-3D failed: ' + error.message, true);
    addMessage('assistant', 'Error: ' + error.message);
  } finally {
    finishGenStats(stats, state);
    els.submit.disabled = false;
  }
}

function setMode(mode) {
  currentMode = mode;
  updateWelcome();
  const imageLabel = document.getElementById('image3dLabel');
  document.getElementById('text3dModelControl').hidden = !paiEnabled && mode !== 'text3d';
  document.getElementById('image3dActions').hidden = !paiEnabled && mode !== 'image3d';
  document.getElementById('clearPaiImage').hidden = !document.getElementById('image3dInput').files.length;
  imageLabel.hidden = mode !== 'image3d';
  imageLabel.style.display = mode === 'image3d' ? 'block' : 'none';
  els.message.style.display = mode === 'image3d' ? 'none' : '';
  document.querySelectorAll('.mode-tab[data-mode]').forEach((tab) => {
    tab.hidden = paiEnabled;
    tab.classList.toggle('active', tab.dataset.mode === mode);
    tab.setAttribute('aria-pressed', String(!paiEnabled && tab.dataset.mode === mode));
  });
  const selectedTab = document.querySelector('.mode-tab[data-mode="' + mode + '"]');
  document.getElementById('currentModeLabel').textContent = paiEnabled ? 'PAI routing' : selectedTab.textContent.trim();
  const hint = document.getElementById('inputHint');
  const submit = els.submit;
  if (mode === 'image') {
    els.message.placeholder = 'Describe the image to generate… (Enter to generate)';
    submit.innerHTML = '<i data-lucide="image" aria-hidden="true"></i>';
    hint.textContent = 'Generates an image via Open Fantasia (:8765).';
  } else if (mode === 'video') {
    els.message.placeholder = 'Describe the video to generate… (Enter to generate)';
    submit.innerHTML = '<i data-lucide="video" aria-hidden="true"></i>';
    hint.textContent = 'Generates a short video via Open Fantasia (:8765). May take a few minutes.';
  } else if (mode === 'audio') {
    els.message.placeholder = 'Type text to speak… (Enter to synthesize)';
    submit.innerHTML = '<i data-lucide="volume-2" aria-hidden="true"></i>';
    hint.textContent = 'Synthesizes speech via Olly Voice (:8766).';
  } else if (mode === 'scene') {
    els.message.placeholder = 'Describe a 3D scene… (Enter to generate)';
    submit.innerHTML = '<i data-lucide="shapes" aria-hidden="true"></i>';
    hint.textContent = 'The selected text model describes a primitive scene; the server returns a GLB. Streaming is disabled for this request.';
  } else if (mode === 'image3d') {
    submit.innerHTML = '<i data-lucide="box" aria-hidden="true"></i>';
    hint.textContent = 'Converts an image via the local TripoSR service. Transparent or plain-background objects work best.';
  } else if (mode === 'text3d') {
    els.message.placeholder = 'Describe an object to generate as a 3D model… (Enter to generate)';
    submit.innerHTML = '<i data-lucide="sparkles" aria-hidden="true"></i>';
    hint.textContent = 'Open Fantasia generates an image, then TripoSR converts it to 3D.';
  } else {
    els.message.placeholder = 'Type your message here… (Enter to send, Shift+Enter for newline)';
    submit.innerHTML = '<i data-lucide="send" aria-hidden="true"></i>';
    hint.textContent = 'Responses stream in real time. Reasoning models show their thinking.';
  }
  if (paiEnabled) {
    imageLabel.hidden = false;
    imageLabel.style.display = 'block';
    els.message.style.display = '';
    els.message.placeholder = 'Ask or describe what you want to create…';
    submit.innerHTML = '<i data-lucide="send" aria-hidden="true"></i>';
    hint.textContent = 'PAI chooses a pipeline using the selected chat model.';
  }
  setGenStatus('');
  renderIcons();
}

async function executePaiRoute(route, prompt) {
  paiPending = null;
  document.getElementById('paiChoices').hidden = true;
  els.message.value = prompt;
  if (route === 'chat' || route === 'scene') return sendChat(route);
  if (route === 'image') return generateImage(true);
  if (route === 'video') return generateVideo(true);
  if (route === 'audio') return generateAudio(true);
  if (route === 'image3d') return generateImage3D();
  if (route === 'text3d') return generateText3D();
}

async function routePai() {
  const text = els.message.value.trim();
  const file = document.getElementById('image3dInput').files[0];
  if (!text && !file) return;
  if (!els.model.value) { setGenStatus('Select a local chat model for PAI routing.', true); return; }
  const prompt = paiPending ? paiPending.prompt : text;
  const clarification = paiPending ? text : '';
  els.submit.disabled = true;
  setGenStatus('Classifying with the selected local model…');
  try {
    const response = await fetch('/route-intent', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: els.model.value, prompt: prompt || 'Convert this image to 3D', has_image: !!file, clarification }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Routing failed (HTTP ' + response.status + ')');
    setGenStatus('');
    if (data.route === 'clarify' || data.route === '3d_choice') {
      paiPending = { prompt: (prompt || 'Convert this image to 3D') +
        (clarification ? '\n\nClarification: ' + clarification : '') };
      els.message.value = '';
      addMessage('assistant', data.route === '3d_choice'
        ? 'Which 3D pipeline: primitive scene or image then 3D?' : data.question);
      document.getElementById('paiChoices').hidden = data.route !== '3d_choice';
      return;
    }
    await executePaiRoute(data.route, (prompt || 'Convert this image to 3D') +
      (clarification ? '\n\nClarification: ' + clarification : ''));
  } catch (error) {
    setGenStatus('PAI routing failed: ' + error.message, true);
    addMessage('assistant', 'PAI routing failed: ' + error.message);
  } finally {
    els.submit.disabled = false;
  }
}

// ------------------------------------------------------------------
// Custom catalogue pickers (active model + hub search)
// ------------------------------------------------------------------
const MODALITY_LABELS = {
  chat: 'Chat', vision: 'Vision', imagegen: 'Image', video: 'Video',
  voice: 'Voice', embeddings: 'Embed', unknown: 'Other',
};

let modelCatalogueData = [];   // latest /api/tags models
let modelPickerSelected = '';  // currently selected model name
let hubResults = [];           // latest /hub/search results
let hubSelected = '';          // currently selected hub repo id

function selectModelByName(name) {
  modelPickerSelected = name;
  els.model.value = name;
  els.model.dispatchEvent(new Event('change'));
  renderModelPicker();
  renderContextPanel();
}

function renderModelPicker() {
  const list = document.getElementById('modelPickerList');
  const filter = (document.getElementById('modelPickerFilter').value || '').trim().toLowerCase();
  list.replaceChildren();
  const visible = modelCatalogueData.filter((m) => !filter ||
    (m.model || '').toLowerCase().includes(filter));
  if (!modelCatalogueData.length) {
    list.appendChild(buildEmptyState('box', 'No local models yet. Use “Pull model” to download one from the hub.'));
    return;
  }
  if (!visible.length) {
    list.appendChild(buildEmptyState('search-x', 'No models match “' + filter + '”.'));
    return;
  }
  const groupOrder = ['chat', 'vision', 'imagegen', 'video', 'voice', 'embeddings', 'unknown'];
  groupOrder.forEach((mod) => {
    const rows = visible.filter((m) => (m.modality || 'unknown') === mod);
    if (!rows.length) return;
    const label = document.createElement('div');
    label.className = 'picker-group-label';
    label.textContent = MODALITY_LABELS[mod] || mod;
    list.appendChild(label);
    rows.forEach((m) => {
      const row = buildModelRow(m);
      if (modelPickerBulkMode && modelPickerSelection.has(m.model)) row.classList.add('bulk-selected');
      list.appendChild(row);
    });
  });
}

function buildModelRow(m) {
  const row = document.createElement('button');
  row.type = 'button';
  row.className = 'picker-row' + (m.model === modelPickerSelected ? ' selected' : '');
  row.setAttribute('role', 'option');
  row.setAttribute('aria-selected', String(m.model === modelPickerSelected));
  const name = document.createElement('div');
  name.className = 'picker-name';
  name.textContent = m.model;
  row.appendChild(name);
  attachBrandAvatar(row, m.model);
  const sub = document.createElement('div');
  sub.className = 'picker-sub';
  const modBadge = document.createElement('span');
  modBadge.className = 'picker-badge';
  modBadge.textContent = MODALITY_LABELS[m.modality] || m.modality || 'Other';
  sub.appendChild(modBadge);
  if (m['3d_score'] != null) {
    const score = document.createElement('span');
    score.textContent = '3D ' + m['3d_score'] + '/10';
    sub.appendChild(score);
  }
  if (m.size) {
    const size = document.createElement('span');
    size.textContent = fmtBytes(m.size);
    sub.appendChild(size);
  }
  if (m.integrity === 'broken') {
    const broken = document.createElement('span');
    broken.className = 'picker-badge badge-broken';
    broken.textContent = 'broken';
    broken.title = 'Snapshot files are unreadable (broken symlinks from a WSL-side pull). Repair to re-download.';
    sub.appendChild(broken);
  }
  row.appendChild(name);
  row.appendChild(sub);
  const actions = document.createElement('div');
  actions.className = 'picker-actions';
  const check = document.createElement('span');
  check.className = 'picker-check';
  check.textContent = '✓';
  check.title = 'Selected for bulk delete';
  row.appendChild(check);
  row.dataset.model = m.model;
  const info = document.createElement('button');
  info.type = 'button';
  info.className = 'picker-info-btn';
  setIconBtn(info, 'info');
  info.setAttribute('aria-label', 'Info');
  info.title = 'Show model card and details from the Hugging Face hub';
  info.addEventListener('click', (event) => {
    event.stopPropagation();
    openModelInfo(m.model);
  });
  actions.appendChild(info);
  if (m.integrity === 'broken') {
    const repair = document.createElement('button');
    repair.type = 'button';
    repair.className = 'picker-repair-btn';
    setIconBtn(repair, 'wrench');
    repair.setAttribute('aria-label', 'Repair snapshot');
    repair.title = 'Re-download the broken snapshot (cached blobs are reused)';
    repair.addEventListener('click', (event) => {
      event.stopPropagation();
      repairModel(m.model, repair);
    });
    actions.appendChild(repair);
  }
  const del = document.createElement('button');
  del.type = 'button';
  del.className = 'picker-delete-btn';
  setIconBtn(del, 'trash');
  del.setAttribute('aria-label', 'Delete');
  del.title = 'Delete this model from disk';
  del.addEventListener('click', (event) => {
    event.stopPropagation();
    deleteModelFromDisk(m.model);
  });
  actions.appendChild(del);
  row.appendChild(actions);
  row.addEventListener('click', () => {
    if (modelPickerBulkMode) toggleModelSelection(m.model);
    else selectModelByName(m.model);
  });
  return row;
}

// ------------------------------------------------------------------
// Model delete: single + bulk selection
// ------------------------------------------------------------------

let modelPickerBulkMode = false;
const modelPickerSelection = new Set();

function setModelPickerBulkMode(on) {
  modelPickerBulkMode = on;
  if (!on) modelPickerSelection.clear();
  const toggleBtn = document.getElementById('modelPickerBulkBtn');
  if (toggleBtn) {
    toggleBtn.classList.toggle('active', on);
    toggleBtn.setAttribute('aria-pressed', String(on));
    toggleBtn.title = on ? 'Exit selection mode' : 'Select models to delete in bulk';
  }
  const bar = document.getElementById('modelPickerBulkBar');
  if (bar) {
    bar.hidden = !on;
    updateModelPickerBulkBar();
  }
  renderModelPicker();
}

function toggleModelSelection(name) {
  if (modelPickerSelection.has(name)) modelPickerSelection.delete(name);
  else modelPickerSelection.add(name);
  updateModelPickerBulkBar();
  document.querySelectorAll('#modelPickerList .picker-row[data-model]').forEach((row) => {
    row.classList.toggle('bulk-selected', modelPickerSelection.has(row.dataset.model));
  });
}

function updateModelPickerBulkBar() {
  const count = modelPickerSelection.size;
  const countEl = document.getElementById('modelPickerBulkCount');
  if (countEl) countEl.textContent = String(count);
  const delBtn = document.getElementById('modelPickerBulkDeleteBtn');
  if (delBtn) delBtn.disabled = count === 0;
}

async function deleteModelsFromDisk(names) {
  if (!names.length) return;
  const label = names.length === 1 ? names[0] : names.length + ' models';
  if (!window.confirm('Delete ' + label + ' from disk? This cannot be undone.')) return;
  try {
    const res = await fetch('/models/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ models: names }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
    const results = data.results || [];
    const failed = results.filter((r) => !r.deleted);
    if (failed.length) {
      setPullStatus('⚠ Deleted ' + (results.length - failed.length) + '/' + results.length +
        '. Failed: ' + failed.map((r) => r.model + ' (' + r.detail + ')').join('; '), true);
    } else {
      setPullStatus('Deleted ' + label + ' from disk.');
    }
    modelPickerSelection.clear();
    updateModelPickerBulkBar();
    await refreshModels();
  } catch (err) {
    setPullStatus('❌ Delete failed: ' + err.message, true);
  }
}

function deleteModelFromDisk(name) {
  deleteModelsFromDisk([name]);
}

function buildEmptyState(iconName, text) {
  const box = document.createElement('div');
  box.className = 'empty-state';
  const icon = document.createElement('i');
  icon.setAttribute('data-lucide', iconName);
  icon.setAttribute('aria-hidden', 'true');
  const label = document.createElement('span');
  label.textContent = text;
  box.append(icon, label);
  renderIcons();
  return box;
}

const HF_REPO_ID_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;

function openModelInfo(modelName) {
  const modal = document.getElementById('modelInfoModal');
  const body = document.getElementById('modelInfoBody');
  const link = document.getElementById('modelInfoHubLink');
  document.getElementById('modelInfoTitle').lastChild.textContent = modelName;
  const isRepo = HF_REPO_ID_RE.test(modelName);
  if (isRepo) {
    link.href = 'https://huggingface.co/' + modelName;
    link.hidden = false;
  } else {
    link.hidden = true;
  }
  if (!isRepo) {
    body.innerHTML = '<div class="picker-empty">This model is a local file or path, so there is no Hugging Face hub page for it.</div>';
    modal.showModal();
    return;
  }
  body.innerHTML = '<div class="text-sm" style="color:var(--text-muted)">Loading model card…</div>';
  modal.showModal();
  fetch('/hub/model/' + encodeURIComponent(modelName))
    .then(async (res) => {
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
      renderModelInfo(body, data, modelName);
    })
    .catch((err) => {
      body.innerHTML = '<div class="picker-empty">Could not load model card: ' + escapeHtml(err.message) + '</div>';
    });
}

function renderModelInfo(body, info, modelName) {
  const local = modelCatalogueData.find((m) => m.model === modelName);
  const stats = [
    ['Author', info.author || '—'],
    ['License', info.license || '—'],
    ['Downloads', info.downloads != null ? Number(info.downloads).toLocaleString() : '—'],
    ['Likes', info.likes != null ? Number(info.likes).toLocaleString() : '—'],
    ['Last modified', info.last_modified ? String(info.last_modified).slice(0, 10) : '—'],
    ['Local size', local && local.size ? fmtBytes(local.size) : '—'],
  ];
  let html = '<div class="model-info-meta">';
  for (const [label, value] of stats) {
    html += '<div class="stat"><div class="stat-label">' + escapeHtml(label) +
      '</div><div class="stat-value">' + escapeHtml(String(value)) + '</div></div>';
  }
  html += '</div>';

  // Resource requirements vs. this machine's capacity.
  const fit = fitAssessment(info);
  html += '<div class="model-info-section-title">Local resources</div>';
  if (!fit) {
    html += '<div class="picker-empty">Size could not be estimated for this model (no parameter count reported by the hub).</div>';
  } else {
    const cap = fit.cap;
    const meta = FIT_META[fit.level];
    html += '<div class="model-info-resources">';
    html += '<div class="res-row"><span class="res-label">Model ≈ FP16/BF16</span><span class="res-value">' +
      escapeHtml(fmtBytesShort(fit.fp16)) + '</span></div>';
    if (fit.q4 != null) {
      html += '<div class="res-row"><span class="res-label">Model ≈ 4-bit</span><span class="res-value">' +
        escapeHtml(fmtBytesShort(fit.q4)) + '</span></div>';
    }
    if (cap.hasGpu) {
      html += '<div class="res-row"><span class="res-label">VRAM total</span><span class="res-value">' +
        escapeHtml(fmtBytesShort(cap.gpuTotal)) + '</span></div>';
      html += '<div class="res-row"><span class="res-label">VRAM free</span><span class="res-value">' +
        escapeHtml(fmtBytesShort(cap.gpuFree)) + '</span></div>';
    } else {
      html += '<div class="res-row"><span class="res-label">VRAM</span><span class="res-value">no GPU detected</span></div>';
    }
    if (cap.ramAvailable != null) {
      html += '<div class="res-row"><span class="res-label">RAM available</span><span class="res-value">' +
        escapeHtml(fmtBytesShort(cap.ramAvailable)) + '</span></div>';
    }
    html += '<div class="res-row"><span class="res-label">Verdict</span><span class="res-value">' +
      '<span class="picker-badge fit-badge fit-' + fit.level + '">' + escapeHtml(meta.label) + '</span></span></div>';
    html += '<div class="res-note">' + escapeHtml(meta.title) + ' Weights-only estimate; runtime adds KV-cache and overhead.</div>';
    html += '</div>';
  }

  // Downloadable weight files actually present on the hub, per variant/backend.
  html += '<div class="model-info-section-title">Download variants</div>';
  const files = info.files || [];
  if (files.length) {
    html += '<div class="variant-list" id="variantList"></div>';
    const note = files.some((f) => f.backend === 'transformers')
      ? '<div class="res-note">Safetensors weights run via transformers; large models are auto-quantized to 4-bit at load time. GGUF files run natively on llama.cpp.</div>'
      : '';
    html += note;
  } else {
    html += '<div class="picker-empty">No downloadable weight files were reported by the hub for this repo.</div>';
  }
  const quantRepos = info.quantized_repos || [];
  if (quantRepos.length) {
    html += '<div class="quant-repos-title">Quantized versions on the hub</div>';
    html += '<div class="quant-list" id="quantRepoList"></div>';
  }

  const tags = (info.tags || []).filter((t) =>
    !t.startsWith('region:') && !t.startsWith('arxiv:') && t !== 'transformers');
  if (tags.length) {
    html += '<div class="model-info-tags">' +
      tags.slice(0, 12).map((t) => '<span class="picker-badge">' + escapeHtml(t) + '</span>').join('') +
      '</div>';
  }
  if (info.card) {
    html += '<div class="model-info-card">' + escapeHtml(info.card) + '</div>';
  } else {
    html += '<div class="picker-empty">No model card (README.md) found on the hub for this repo.</div>';
  }
  body.innerHTML = html;
  // Quantized repo rows contain clickable links, so build them as DOM nodes.
  const quantList = body.querySelector('#quantRepoList');
  if (quantList) {
    for (const qr of quantRepos) {
      const row = document.createElement('div');
      row.className = 'quant-row';
      const link = document.createElement('a');
      link.href = 'https://huggingface.co/' + qr.id;
      link.target = '_blank';
      link.rel = 'noopener';
      link.className = 'quant-repo-link';
      link.textContent = qr.id;
      row.appendChild(link);
      const meta = [];
      if (qr.downloads != null) meta.push(Number(qr.downloads).toLocaleString() + ' downloads');
      if (qr.likes != null) meta.push('♥ ' + qr.likes);
      const metaEl = document.createElement('span');
      metaEl.className = 'quant-size';
      metaEl.textContent = meta.join(' · ');
      row.appendChild(metaEl);
      quantList.appendChild(row);
    }
  }
  // Download variant rows: one Pull button per concrete artifact.
  const variantList = body.querySelector('#variantList');
  if (variantList) {
    for (const f of files) {
      variantList.appendChild(buildVariantRow(modelName, f));
    }
  }
}

function buildVariantRow(repoId, file) {
  const row = document.createElement('div');
  row.className = 'variant-row';

  const label = document.createElement('div');
  label.className = 'variant-label';
  if (file.kind === 'safetensors') {
    label.textContent = 'Full precision' + (file.shard_count > 1 ? ' (' + file.shard_count + ' shards)' : '');
  } else if (file.kind === 'gguf') {
    const base = (file.rfilename || '').split('/').pop();
    label.textContent = file.shard_count > 1
      ? base.replace(/[-._]\d{2,5}-of-\d{2,5}\.gguf$/i, '') + ' (' + file.shard_count + ' parts)'
      : base;
  } else {
    label.textContent = file.rfilename || 'weights';
  }
  row.appendChild(label);

  const badges = document.createElement('div');
  badges.className = 'variant-badges';
  if (file.quant) {
    const qb = document.createElement('span');
    qb.className = 'picker-badge badge-quant';
    qb.textContent = file.quant;
    badges.appendChild(qb);
  }
  const bb = document.createElement('span');
  bb.className = 'picker-badge badge-backend badge-backend-' + file.backend;
  bb.textContent = file.backend === 'gguf' ? 'llama.cpp' : 'transformers';
  bb.title = file.backend === 'gguf'
    ? 'Runs natively on the llama.cpp backend — no load-time quantization needed.'
    : 'Runs via transformers; models over the size threshold are auto-quantized to 4-bit at load time.';
  badges.appendChild(bb);
  row.appendChild(badges);

  const size = document.createElement('span');
  size.className = 'quant-size';
  size.textContent = file.size_bytes != null ? fmtBytesShort(file.size_bytes) : 'size unknown';
  row.appendChild(size);

  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'picker-info-btn variant-pull-btn';
  btn.textContent = 'Pull';
  btn.addEventListener('click', async () => {
    btn.disabled = true;
    try {
      if (file.part_files && file.part_files.length > 1) {
        // Multi-part quantized upload: pull each part sequentially.
        for (const part of file.part_files) {
          await startPull(repoId + '/' + part, 'auto', false);
        }
      } else {
        // Single GGUF file pulls as "repo/file.gguf"; safetensors pulls the repo.
        const target = file.rfilename ? repoId + '/' + file.rfilename : repoId;
        await startPull(target, 'auto', false);
      }
    } finally {
      btn.disabled = false;
    }
  });
  row.appendChild(btn);
  return row;
}

async function repairModel(model, button) {
  if (button) button.disabled = true;
  try {
    const res = await fetch('/models/repair', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
    setPullStatus('Repair started for ' + model + '.');
    await refreshPullJobs();
  } catch (err) {
    setPullStatus('❌ Repair failed: ' + err.message, true);
    if (button) button.disabled = false;
  }
}

// ------------------------------------------------------------------
// Provider brand avatars (hardcoded map; the HF API exposes no avatar
// data, so known providers get locally-served logo files from
// static/brands/ and everyone else falls back to a colored monogram).
// Keys are normalized provider names (lowercase, alphanumeric only).
// ------------------------------------------------------------------
const BRAND_LOGOS = {
  qwen: { name: 'Qwen', color: '#6148dB', file: 'qwen.svg' },
  meta: { name: 'Meta', color: '#0866ff', file: 'meta.svg' },
  mistralai: { name: 'Mistral', color: '#fa500f', file: 'mistral-ai.svg' },
  google: { name: 'Google', color: '#4285f4', file: 'google.svg' },
  googlebert: { name: 'Google', color: '#4285f4', file: 'google.svg' },
  microsoft: { name: 'Microsoft', color: '#5e5e5e', file: 'microsoft.svg' },
  deepseekai: { name: 'DeepSeek', color: '#4d6bfe', file: 'deepseek.svg' },
  unsloth: { name: 'Unsloth', color: '#ff9500', file: null },
  nvidia: { name: 'NVIDIA', color: '#76b900', file: 'nvidia.svg' },
  cohereforai: { name: 'Cohere', color: '#391D1F', file: 'cohere.svg' },
  bartowski: { name: 'Bartowski', color: '#e05c5c', file: null },
  sentencetransformers: { name: 'Sentence Transformers', color: '#f59e0b', file: null },
  liquidai: { name: 'Liquid', color: '#0ea5e9', file: null },
  huggingfacethb: { name: 'HuggingFace', color: '#ff9d00', file: null },
  baai: { name: 'BAAI', color: '#e11d48', file: null },
  lmstudiocommunity: { name: 'LM Studio', color: '#8a63d2', file: null },
  tencent: { name: 'Tencent', color: '#2674ce', file: null },
  thudm: { name: 'THUDM', color: '#3b82f6', file: null },
  openai: { name: 'OpenAI', color: '#10a37f', file: 'openai.svg' },
  openaicommunity: { name: 'OpenAI', color: '#10a37f', file: 'openai.svg' },
  stabilityai: { name: 'Stability AI', color: '#a855f7', file: null },
  moonshotai: { name: 'Moonshot', color: '#1f2937', file: null },
  minimax: { name: 'MiniMax', color: '#c34f4f', file: 'minimax.svg' },
  minimaxai: { name: 'MiniMax', color: '#c34f4f', file: 'minimax.svg' },
  phi3: { name: 'Phi', color: '#7c3aed', file: null },
};

// Monogram fallback: first letters of the org name on a brand-colored chip.
function brandMonogram(provider, color) {
  const letters = provider.replace(/[^a-zA-Z0-9]/g, '').slice(0, 2);
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">' +
    '<rect width="32" height="32" rx="7" fill="' + color + '"/>' +
    '<text x="16" y="21" font-family="Segoe UI,system-ui,sans-serif" font-size="13"' +
    ' font-weight="700" fill="#fff" text-anchor="middle">' + letters.toUpperCase() + '</text></svg>';
  return 'data:image/svg+xml;utf8,' + encodeURIComponent(svg);
}

function brandLogoFor(modelId) {
  const provider = String(modelId || '').split('/')[0];
  const norm = provider.toLowerCase().replace(/[^a-z0-9]/g, '');
  const brand = BRAND_LOGOS[norm];
  if (!brand) return null; // unknown providers get no avatar
  if (brand.file) return '/static/brands/' + brand.file;
  return brandMonogram(provider, brand.color);
}

// Insert a brand avatar chip as the first grid cell of a picker row.
function attachBrandAvatar(row, modelId) {
  const src = brandLogoFor(modelId);
  if (!src) return;
  const chip = document.createElement('span');
  chip.className = 'picker-brand-chip';
  const img = document.createElement('img');
  img.className = 'picker-brand';
  img.src = src;
  img.alt = '';
  img.decoding = 'async';
  img.addEventListener('error', () => img.remove(), { once: true });
  chip.appendChild(img);
  row.insertBefore(chip, row.firstChild);
}

// Replace a button's text with an inline lucide SVG (no global icon pass needed).
function setIconBtn(btn, iconName) {
  btn.classList.add('picker-icon-btn');
  btn.innerHTML = ICON_SVG[iconName] || '';
}

const ICON_SVG = {
  info: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>',
  trash: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/></svg>',
  wrench: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>',
};

// Build one hub model row shared by the trending catalogue and live search results.
function buildHubRow(m) {
  const row = document.createElement('button');
  row.type = 'button';
  row.className = 'picker-row' + (m.id === hubSelected ? ' selected' : '');
  row.setAttribute('role', 'option');
  row.setAttribute('aria-selected', String(m.id === hubSelected));
  const name = document.createElement('div');
  name.className = 'picker-name';
  name.textContent = m.id;
  row.appendChild(name);
  attachBrandAvatar(row, m.id);
  const sub = document.createElement('div');
  sub.className = 'picker-sub';
  const modBadge = document.createElement('span');
  modBadge.className = 'picker-badge';
  modBadge.textContent = MODALITY_LABELS[m.modality] || m.pipeline_tag || 'model';
  sub.appendChild(modBadge);
  if (m.author) {
    const author = document.createElement('span');
    author.textContent = m.author;
    sub.appendChild(author);
  }
  if (m.downloads != null) {
    const dl = document.createElement('span');
    dl.textContent = (m.downloads / 1000).toFixed(1) + 'k downloads';
    sub.appendChild(dl);
  }
  if (m.likes != null) {
    const likes = document.createElement('span');
    likes.textContent = '♥ ' + m.likes;
    sub.appendChild(likes);
  }
  if (m.last_modified) {
    const mod = document.createElement('span');
    mod.textContent = 'updated ' + m.last_modified.slice(0, 10);
    sub.appendChild(mod);
  }
  if (m.gated) {
    const gated = document.createElement('span');
    gated.className = 'picker-badge badge-gated';
    gated.textContent = 'gated';
    sub.appendChild(gated);
  }
  if (m.format) {
    const fmt = document.createElement('span');
    fmt.className = 'picker-badge badge-backend badge-backend-' + m.format;
    fmt.textContent = m.format === 'gguf' ? 'GGUF · llama.cpp' : 'safetensors · transformers';
    fmt.title = m.format === 'gguf'
      ? 'Pulls run natively on the llama.cpp backend.'
      : 'Runs via transformers; large models are auto-quantized to 4-bit at load time.';
    sub.appendChild(fmt);
  }
  row.appendChild(name);
  row.appendChild(sub);
  const actions = document.createElement('div');
  actions.className = 'picker-actions';
  const info = document.createElement('button');
  info.type = 'button';
  info.className = 'picker-info-btn';
  setIconBtn(info, 'info');
  info.setAttribute('aria-label', 'Info');
  info.title = 'Show model card and details from the Hugging Face hub';
  info.addEventListener('click', (event) => {
    event.stopPropagation();
    openModelInfo(m.id);
  });
  actions.appendChild(info);
  row.appendChild(actions);
  row.addEventListener('click', () => {
    hubSelected = m.id;
    const select = document.getElementById('hubSelect');
    if (!Array.from(select.options).some((o) => o.value === m.id)) {
      const opt = document.createElement('option');
      opt.value = m.id;
      opt.textContent = m.id;
      select.appendChild(opt);
    }
    select.value = m.id;
    renderHubCatalogue();
  });
  return row;
}

function renderHubCatalogue() {
  const container = document.getElementById('hubCatalogue');
  container.replaceChildren();
  if (!hubResults.length) { container.hidden = true; return; }
  container.hidden = false;
  hubResults.forEach((m) => container.appendChild(buildHubRow(m)));
  renderHubFitBadges();
}

// ------------------------------------------------------------------
// Local-fit estimation: compare hub model size estimates with device capacity
// ------------------------------------------------------------------
let systemResources = null;

function fmtBytesShort(n) {
  if (n == null) return '?';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let v = n; let i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return (v >= 10 ? v.toFixed(0) : v.toFixed(1)) + ' ' + units[i];
}

// Rough weights→bytes factor per precision (weights only; runtime overhead extra).
const DTYPE_BYTES = { fp16: 2, bf16: 2, q4: 0.55, q8: 1.05 };

async function fetchSystemResources() {
  try {
    const res = await fetch('/system/resources');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    systemResources = await res.json();
  } catch (err) {
    systemResources = null;
  }
  renderHubFitBadges();
}

function systemCapacity() {
  if (!systemResources) return null;
  const gpus = systemResources.gpus || [];
  const gpuTotal = gpus.reduce((s, g) => s + (g.total_bytes || 0), 0);
  const gpuFree = gpus.reduce((s, g) => s + (g.free_bytes || 0), 0);
  return {
    gpuTotal, gpuFree,
    ramTotal: systemResources.ram_total_bytes,
    ramAvailable: systemResources.ram_available_bytes,
    hasGpu: gpuTotal > 0,
  };
}

// Estimate the on-disk / VRAM footprint of a hub model at a given precision.
// Prefers the hub's exact safetensors param count; falls back to the model id.
function estimateModelBytes(m, dtype) {
  if (m.estimated_bytes != null) return m.estimated_bytes * DTYPE_BYTES[dtype];
  const id = (m.id || '').toLowerCase();
  const num = id.match(/(\d+(?:\.\d+)?)\s*b\b/);
  if (!num) return null;
  return parseFloat(num[1]) * 1e9 * DTYPE_BYTES[dtype];
}

function fitAssessment(m) {
  const cap = systemCapacity();
  if (!cap) return null;
  const fp16 = estimateModelBytes(m, 'fp16');
  if (fp16 == null) return null;
  const q4 = estimateModelBytes(m, 'q4');
  const fitsGpuFp16 = cap.gpuTotal >= fp16;
  const fitsGpuQ4 = q4 != null && cap.gpuTotal >= q4;
  const fitsRam = cap.ramAvailable != null && cap.ramAvailable >= fp16;
  let level;
  if (fitsGpuFp16) level = 'ok';
  else if (fitsGpuQ4) level = 'tight';
  else if (fitsRam) level = 'cpu';
  else level = 'no';
  return { fp16, q4, level, cap };
}

const FIT_META = {
  ok: { label: 'FITS', title: 'Model weights fit fully in VRAM at FP16/BF16.' },
  tight: { label: 'Q4', title: 'Too big for VRAM at FP16; fits at 4-bit quantization.' },
  cpu: { label: 'CPU', title: 'Does not fit in VRAM; can run from system RAM (slower).' },
  no: { label: 'TOO BIG', title: 'Estimated footprint exceeds both VRAM and available RAM.' },
};

function renderHubFitBadges() {
  const container = document.getElementById('hubCatalogue');
  if (container.hidden) return;
  const rows = container.querySelectorAll('.picker-row');
  hubResults.forEach((m, i) => {
    const row = rows[i];
    if (!row) return;
    const fit = fitAssessment(m);
    const existing = row.querySelector('.picker-badge.fit-badge');
    if (existing) existing.remove();
    if (!fit) return;
    const meta = FIT_META[fit.level];
    const badge = document.createElement('span');
    badge.className = 'picker-badge fit-badge fit-' + fit.level;
    badge.textContent = meta.label + ' · ~' + fmtBytesShort(fit.fp16);
    badge.title = meta.title + ' FP16 ≈ ' + fmtBytesShort(fit.fp16) +
      (fit.q4 != null ? ', 4-bit ≈ ' + fmtBytesShort(fit.q4) : '') +
      (fit.cap.gpuTotal ? ' · VRAM ' + fmtBytesShort(fit.cap.gpuTotal) : ' · no GPU');
    const sub = row.querySelector('.picker-sub');
    sub.insertBefore(badge, sub.firstChild);
  });
}

// ------------------------------------------------------------------
// Pull model (searchable Hub select + progress)
// ------------------------------------------------------------------
let hubTrending = [];          // cached trending catalogue (sorted by downloads)
let hubTrendingLoadedAt = 0;   // epoch ms of the cached catalogue
let hubTrendingLoading = false;
const HUB_TRENDING_TTL_MS = 30 * 60 * 1000;

function setHubCatalogueLoading(message) {
  const container = document.getElementById('hubCatalogue');
  container.hidden = false;
  container.innerHTML = '<div class="picker-empty">' + escapeHtml(message) + '</div>';
}

function renderTrendingCatalogue() {
  hubResults = hubTrending;
  renderHubCatalogue();
}

async function loadTrendingCatalogue(force) {
  const container = document.getElementById('hubCatalogue');
  const refreshBtn = document.getElementById('pullRefreshBtn');
  if (hubTrendingLoading) return;
  if (!force && hubTrending.length && Date.now() - hubTrendingLoadedAt < HUB_TRENDING_TTL_MS) {
    renderTrendingCatalogue();
    return;
  }
  hubTrendingLoading = true;
  if (refreshBtn) refreshBtn.disabled = true;
  setHubCatalogueLoading('Loading trending models…');
  try {
    // Sort by downloads so the cached catalogue is a trending list.
    const res = await fetch('/hub/search?q=&limit=50&sort=downloads');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    hubTrending = data.models || [];
    hubTrendingLoadedAt = Date.now();
    renderTrendingCatalogue();
    fetchSystemResources();
  } catch (err) {
    container.replaceChildren();
    if (hubTrending.length) {
      container.appendChild(buildEmptyState('wifi-off', 'Could not refresh the catalogue: ' + err.message));
      renderTrendingCatalogue();
    } else {
      container.appendChild(buildEmptyState('wifi-off', 'Could not load trending models: ' + err.message));
    }
  } finally {
    hubTrendingLoading = false;
    if (refreshBtn) refreshBtn.disabled = false;
  }
}
async function searchHub() {
  const q = document.getElementById('pullSearch').value.trim();
  const container = document.getElementById('hubCatalogue');
  hubSelected = '';
  document.getElementById('hubSelect').value = '';
  if (!q) {
    // Empty query: fall back to the cached trending catalogue.
    loadTrendingCatalogue(false);
    return;
  }
  container.hidden = false;
  container.innerHTML = '<div class="picker-empty">Searching…</div>';
  try {
    const res = await fetch('/hub/search?q=' + encodeURIComponent(q) + '&limit=25');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    hubResults = data.models || [];
    if (!hubResults.length) {
      container.replaceChildren();
      container.appendChild(buildEmptyState('search-x', 'No models found for this search.'));
      return;
    }
    renderHubCatalogue();
  } catch (err) {
    hubResults = [];
    container.innerHTML = '<div class="picker-empty">Error: ' + escapeHtml(err.message) + '</div>';
  }
}

function setPullStatus(msg, isError) {
  const status = document.getElementById('pullStatus');
  status.style.display = 'block';
  status.textContent = msg || '';
  status.style.color = isError ? 'var(--danger)' : 'var(--text-muted)';
  if (!msg) status.style.display = 'none';
}

let refreshingPullJobs = false;
let retryingPull = false;
let pullJobsSnapshot = '';
const pullJobStates = new Map();

async function startPull(model, quantize = 'auto', init = false) {
  setPullStatus('Starting pull of ' + model + '…');
  try {
    const res = await fetch('/pull', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, quantize, init }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Pull failed (HTTP ' + res.status + ')');
    }
    await res.json();
    setPullStatus('Pull accepted for ' + model + '.');
    await refreshPullJobs();
  } catch (err) {
    setPullStatus('❌ ' + err.message, true);
  }
}

async function pullModel() {
  const model = (hubSelected || document.getElementById('hubSelect').value).trim();
  if (!model) {
    setPullStatus('Search the Hub and select a model to pull.', true);
    return;
  }
  const button = document.getElementById('pullBtn');
  button.disabled = true;
  try { await startPull(model); } finally { button.disabled = false; }
}

async function refreshPullJobs() {
  if (refreshingPullJobs) return;
  const container = document.getElementById('pullJobs');
  refreshingPullJobs = true;
  try {
    const response = await fetch('/jobs');
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const jobs = (await response.json()).jobs;
    const selected = jobs.filter((job) => job.status === 'running' || job.status === 'queued')
      .concat(jobs.filter((job) => job.status !== 'running' && job.status !== 'queued').slice(0, 10));
    const details = await Promise.all(selected.map(async (job) => {
      const result = await fetch('/jobs/' + encodeURIComponent(job.id));
      if (!result.ok) throw new Error('Job ' + job.id.slice(0, 8) + ': HTTP ' + result.status);
      return result.json();
    }));
    if (details.some((job) => job.status === 'succeeded' &&
        ['running', 'queued'].includes(pullJobStates.get(job.id)))) refreshModels();
    details.forEach((job) => pullJobStates.set(job.id, job.status));
    const snapshot = JSON.stringify(details);
    if (snapshot === pullJobsSnapshot) return;
    pullJobsSnapshot = snapshot;
    const historyOpen = Boolean(container.querySelector('.pull-history[open]'));
    const openDetails = new Set(Array.from(container.querySelectorAll('.pull-job-detail[open]'),
      (detail) => detail.dataset.jobId));
    const scrollPositions = new Map(Array.from(container.querySelectorAll('.pull-jobs-list'),
      (list) => [list.dataset.kind, list.scrollTop]));
    const focused = container.contains(document.activeElement) ? document.activeElement.dataset.focusKey : null;
    container.replaceChildren();
    const activeList = document.createElement('div');
    activeList.className = 'pull-jobs-list';
    activeList.dataset.kind = 'active';
    activeList.dataset.focusKey = 'active-list';
    activeList.setAttribute('aria-label', 'Active pulls');
    const history = document.createElement('details');
    history.className = 'pull-history';
    history.open = historyOpen;
    const summary = document.createElement('summary');
    const historyList = document.createElement('div');
    historyList.className = 'pull-jobs-list';
    historyList.dataset.kind = 'history';
    historyList.dataset.focusKey = 'history-list';
    historyList.setAttribute('aria-label', 'Recent pull history');
    historyList.tabIndex = 0;
    let activeCount = 0;
    let historyCount = 0;
    for (const job of details) {
      const card = document.createElement('div');
      card.className = 'model-meta pull-job';
      const title = document.createElement('strong');
      title.className = 'pull-job-title';
      title.textContent = job.model;
      card.appendChild(title);
      const state = document.createElement('div');
      state.className = 'pull-job-state';
      state.textContent = job.status + ' · ' + job.id.slice(0, 8);
      card.appendChild(state);
      const active = job.status === 'running' || job.status === 'queued';
      if (active) {
        const progress = document.createElement('progress');
        progress.max = 1;
        progress.setAttribute('aria-label', 'Download progress for ' + job.model);
        if (typeof job.progress === 'number' && job.total_bytes > 0) {
          progress.value = Math.max(0, Math.min(1, job.progress));
        }
        card.appendChild(progress);
        const bytes = document.createElement('div');
        bytes.textContent = 'Cached: ' + ((job.downloaded_bytes || 0) / (1024 ** 3)).toFixed(2) +
          ' GiB' + (job.total_bytes > 0 ? ' / ~' + (job.total_bytes / (1024 ** 3)).toFixed(2) + ' GiB (estimated)' : ' · total unknown');
        card.appendChild(bytes);
      }
      if (job.status === 'failed') {
        const detail = document.createElement('details');
        detail.className = 'pull-job-detail';
        detail.dataset.jobId = job.id;
        detail.open = openDetails.has(job.id);
        const detailSummary = document.createElement('summary');
        detailSummary.textContent = 'Error details';
        detailSummary.dataset.focusKey = job.id + ':detail';
        const error = document.createElement('pre');
        error.textContent = job.error || 'Pull failed; no error details available.';
        detail.append(detailSummary, error);
        card.appendChild(detail);
        const retry = document.createElement('button');
        retry.type = 'button';
        retry.className = 'ui-button ui-outline ui-button-sm';
        retry.textContent = 'Retry / resume';
        retry.dataset.focusKey = job.id + ':retry';
        retry.disabled = retryingPull || details.some((other) =>
          other.model === job.model && (other.status === 'running' || other.status === 'queued'));
        retry.addEventListener('click', async () => {
          retryingPull = true;
          retry.disabled = true;
          try { await startPull(job.model, job.quantize || 'auto', Boolean(job.init)); }
          finally { retryingPull = false; pullJobsSnapshot = ''; await refreshPullJobs(); }
        });
        card.appendChild(retry);
      }
      if (job.status === 'succeeded' && job.local_path) {
        const detail = document.createElement('details');
        detail.className = 'pull-job-detail';
        detail.dataset.jobId = job.id;
        detail.open = openDetails.has(job.id);
        const detailSummary = document.createElement('summary');
        detailSummary.textContent = 'Snapshot path';
        detailSummary.dataset.focusKey = job.id + ':detail';
        const path = document.createElement('pre');
        path.textContent = job.local_path;
        detail.append(detailSummary, path);
        card.appendChild(detail);
      }
      if (active) { activeCount++; activeList.appendChild(card); }
      else { historyCount++; historyList.appendChild(card); }
    }
    if (activeCount) {
      activeList.tabIndex = 0;
      container.appendChild(activeList);
    }
    if (historyCount) {
      summary.textContent = 'Recent pulls (' + historyCount + ')';
      summary.dataset.focusKey = 'history';
      history.append(summary, historyList);
      container.appendChild(history);
    }
    if (!details.length) {
      container.replaceChildren();
      container.appendChild(buildEmptyState('download', 'No recent pulls.'));
    }
    for (const list of container.querySelectorAll('.pull-jobs-list')) {
      list.scrollTop = scrollPositions.get(list.dataset.kind) || 0;
    }
    if (focused) {
      const replacement = Array.from(container.querySelectorAll('[data-focus-key]'))
        .find((element) => element.dataset.focusKey === focused);
      if (replacement) replacement.focus({ preventScroll: true });
    }
  } catch (error) {
    container.textContent = 'Unable to load pull jobs: ' + error.message;
    pullJobsSnapshot = '';
  } finally {
    refreshingPullJobs = false;
  }
}

// ------------------------------------------------------------------
// Event wiring
// ------------------------------------------------------------------
function handleSubmit() {
  if (els.submit.disabled) return;
  if (paiEnabled) { routePai(); return; }
  if (currentMode === 'image') { generateImage(); return; }
  if (currentMode === 'video') { generateVideo(); return; }
  if (currentMode === 'audio') { generateAudio(); return; }
  if (currentMode === 'image3d') { generateImage3D(); return; }
  if (currentMode === 'text3d') { generateText3D(); return; }
  sendChat();
}

function init() {
  renderIcons();
  setupGenerationOptions();
  const text3dModel = document.getElementById('text3dImageModel');
  try { text3dModel.value = localStorage.getItem('pai-text3d-image-model') || ''; }
  catch (error) { console.warn('Could not restore 3D image model:', error); }
  text3dModel.addEventListener('change', () => {
    try { localStorage.setItem('pai-text3d-image-model', text3dModel.value.trim()); }
    catch (error) { console.warn('Could not save 3D image model:', error); }
  });
  const modeMenu = document.getElementById('modeMenu');
  modeMenu.querySelectorAll('.mode-menu-items button').forEach((button) => {
    button.addEventListener('click', () => { modeMenu.open = false; });
  });
  document.addEventListener('click', (event) => {
    if (modeMenu.open && !modeMenu.contains(event.target)) modeMenu.open = false;
  });
  modeMenu.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && modeMenu.open) {
      event.preventDefault();
      modeMenu.open = false;
      modeMenu.querySelector('summary').focus();
    }
  });
  setMode(currentMode);
  document.getElementById('paiToggle').addEventListener('click', (event) => {
    paiEnabled = !paiEnabled;
    paiPending = null;
    document.getElementById('paiChoices').hidden = true;
    event.currentTarget.setAttribute('aria-pressed', String(paiEnabled));
    event.currentTarget.classList.toggle('active', paiEnabled);
    event.currentTarget.textContent = 'PAI routing: ' + (paiEnabled ? 'on' : 'off');
    setMode(currentMode);
  });
  document.getElementById('paiScene').addEventListener('click', () => {
    if (paiPending) executePaiRoute('scene', paiPending.prompt);
  });
  document.getElementById('paiText3d').addEventListener('click', () => {
    if (paiPending) executePaiRoute('text3d', paiPending.prompt);
  });
  document.getElementById('clearPaiImage').addEventListener('click', () => {
    document.getElementById('image3dInput').value = '';
    document.getElementById('image3dName').textContent = 'No file selected';
    document.getElementById('clearPaiImage').hidden = true;
  });
  document.getElementById('image3dInput').addEventListener('change', (event) => {
    const file = event.target.files[0];
    document.getElementById('image3dName').textContent = file ? file.name : 'No file selected';
    document.getElementById('clearPaiImage').hidden = !file;
  });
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

  document.querySelectorAll('.mode-tab[data-mode]').forEach((tab) => {
    tab.addEventListener('click', () => setMode(tab.dataset.mode));
  });

  document.getElementById('refreshModels').addEventListener('click', refreshModels);
  document.getElementById('clearChat').addEventListener('click', () => {
    if (threeViewerModule) threeViewerModule.disposeViewers();
    modelUrls.forEach((url) => URL.revokeObjectURL(url));
    modelUrls.clear();
    els.messages.innerHTML = '';
    updateWelcome();
    conversation = [];
    renderContextPanel();
    els.tokens.textContent = '—';
    els.tokPerSec.textContent = '—';
    els.genTime.textContent = '—';
    document.getElementById('genState').textContent = 'Waiting for a response';
  });
  document.getElementById('pullBtn').addEventListener('click', pullModel);
  document.getElementById('sample3d').addEventListener('click', show3DSample);
  document.getElementById('pullSearchBtn').addEventListener('click', searchHub);
  document.getElementById('pullRefreshBtn').addEventListener('click', () => {
    document.getElementById('pullSearch').value = '';
    loadTrendingCatalogue(true);
  });
  document.getElementById('pullSearch').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); searchHub(); }
  });
  document.getElementById('setupWizardBtn').addEventListener('click', () => {
    openSetupWizard();
    document.getElementById('setupWizardModal').showModal();
  });
  document.querySelectorAll('[data-close-wizard]').forEach((button) => {
    button.addEventListener('click', () => document.getElementById('setupWizardModal').close());
  });
  document.querySelectorAll('[data-close-model-info]').forEach((button) => {
    button.addEventListener('click', () => document.getElementById('modelInfoModal').close());
  });
  els.stop.addEventListener('click', () => {
    if (abortController) abortController.abort();
  });
  els.model.addEventListener('change', () => { updateModelMeta(); renderContextPanel(); });
  document.getElementById('modelPickerFilter').addEventListener('input', renderModelPicker);
  document.getElementById('modelPickerBulkBtn').addEventListener('click', () => {
    setModelPickerBulkMode(!modelPickerBulkMode);
  });
  document.getElementById('modelPickerBulkDeleteBtn').addEventListener('click', () => {
    deleteModelsFromDisk(Array.from(modelPickerSelection));
  });
  document.getElementById('modelPickerBulkCancelBtn').addEventListener('click', () => {
    setModelPickerBulkMode(false);
  });
  document.getElementById('contextCopyBtn').addEventListener('click', copyContextJson);

  refreshModels();
  refreshPullJobs();
  loadTrendingCatalogue(false);
  setInterval(refreshPullJobs, 3000);
  refreshSceneEvaluations();
  setInterval(refreshSceneEvaluations, 5000);
  setInterval(refreshHealth, 2000);
  refreshNodes();
  setInterval(refreshNodes, 30000);
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) { refreshHealth(); refreshNodes(); }
  });
}

// Start
init();

function openDesktopShortcut() {
  const shortcuts = {
    '#pai-settings': ['settingsPanel', 'settingsToggle'],
    '#pai-server-logs': ['monitorPanel', 'monitorToggle'],
  };
  const shortcut = shortcuts[window.location.hash];
  if (!shortcut) return;
  history.replaceState(null, '', window.location.pathname + window.location.search);
  if (shortcut[0] === 'monitorPanel' && !document.getElementById('settingsPanel').hidden) {
    document.getElementById('settingsClose').click();
  }
  if (shortcut[0] === 'settingsPanel' && !document.getElementById('monitorPanel').hidden) {
    document.getElementById('monitorClose').click();
  }
  if (document.getElementById(shortcut[0]).hidden) document.getElementById(shortcut[1]).click();
  if (shortcut[0] === 'monitorPanel') document.getElementById('monitorServerLogCard').scrollIntoView({ block: 'start' });
}

window.addEventListener('hashchange', openDesktopShortcut);
openDesktopShortcut();
