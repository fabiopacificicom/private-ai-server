const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '..', 'desktop', 'dist', 'installer.js'), 'utf8');

function createInstaller({ probe, resume = Promise.resolve(), autostart = () => Promise.resolve(), fetch: fetchService, forceSetup = false }) {
  const elements = new Map();
  const screens = 'abcdefgh'.split('').map((letter, index) => {
    const element = getElement('#screen-' + letter);
    element.dataset.step = String(index + 1);
    element.hidden = index !== 0;
    return element;
  });
  const backButton = getElement('#back');
  const calls = [];
  const errors = [];

  function getElement(selector) {
    if (!elements.has(selector)) {
      elements.set(selector, {
        dataset: {},
        hidden: false,
        disabled: false,
        innerHTML: '',
        textContent: '',
        classList: { add() {}, remove() {}, toggle() {} },
        listeners: {},
        addEventListener(type, handler) { this.listeners[type] = handler; },
        querySelectorAll() { return []; },
        click() {
          if (!this.disabled && this.listeners.click) this.listeners.click({ target: this });
        },
      });
    }
    return elements.get(selector);
  }

  const document = {
    querySelector(selector) {
      return selector === '.screen:not([hidden])'
        ? screens.find((screen) => !screen.hidden)
        : getElement(selector);
    },
    querySelectorAll(selector) {
      if (selector === '.screen') return screens;
      if (selector === '[data-back]') return [backButton];
      throw new Error('Unexpected selector: ' + selector);
    },
  };
  const window = {
    location: { search: forceSetup ? '?setup' : '' },
    __TAURI__: {
      core: {
        invoke(command) {
          calls.push(command);
          if (command === 'resume_stopped_server') return resume;
          if (command === 'enable_desktop_autostart') return autostart();
          return probe;
        },
      },
    },
  };
  const context = vm.createContext({
    window,
    document,
    URLSearchParams,
    fetch: fetchService,
    console: { error: (...args) => errors.push(args) },
    setTimeout: () => 0,
    clearTimeout: () => {},
  });

  vm.runInContext('const isTauri = false; const invoke = false;', context);
  vm.runInContext(source, context);
  return { calls, errors, getElement, backButton };
}

const settle = () => new Promise((resolve) => setImmediate(resolve));
const statuses = [
  { key: 'ai', reachable: true, detail: 'OK' },
  { key: 'imagegen', reachable: true, detail: 'OK' },
  { key: 'voice', reachable: false, detail: 'unreachable' },
];

test('native startup tolerates global collisions and wires the running-server path', async () => {
  const app = createInstaller({ probe: Promise.resolve(statuses) });
  await settle();

  assert.equal(app.getElement('#screen-g').hidden, false);
  assert.deepEqual(app.calls, ['resume_stopped_server', 'probe_services']);
  app.getElement('#rerunSetup').click();
  assert.equal(app.getElement('#screen-b').hidden, false);
  assert.match(app.getElement('#servicesList').innerHTML, /Open Fantasia/);
  assert.equal((app.getElement('#servicesList').innerHTML.match(/>running</g) || []).length, 2);

  app.backButton.click();
  assert.equal(app.getElement('#screen-a').hidden, false);
  assert.match(app.getElement('#detectList').innerHTML, /Private AI Server/);
  app.getElement('#aContinue').click();
  assert.equal(app.getElement('#screen-g').hidden, false);
  app.getElement('#gContinue').click();
  assert.equal(app.getElement('#screen-h').hidden, false);
});

test('offline startup stays responsive and probes only once', async () => {
  let finishProbe;
  const probe = new Promise((resolve) => { finishProbe = resolve; });
  const app = createInstaller({ probe });

  assert.equal(app.getElement('#aContinue').disabled, true);
  assert.match(app.getElement('#detectList').innerHTML, /Detecting services/);
  finishProbe(statuses.map((status) => ({ ...status, reachable: false })));
  await settle();

  assert.equal(app.getElement('#aContinue').disabled, false);
  assert.equal(app.getElement('#screen-a').hidden, false);
  assert.deepEqual(app.calls, ['resume_stopped_server', 'probe_services']);
  app.getElement('#aContinue').click();
  assert.equal(app.getElement('#screen-b').hidden, false);
});

test('startup shows restart progress until the server is ready', async () => {
  let finishResume;
  const resume = new Promise((resolve) => { finishResume = resolve; });
  const app = createInstaller({ resume, probe: Promise.resolve(statuses) });

  assert.equal(app.getElement('#aContinue').disabled, true);
  assert.match(app.getElement('#detectList').innerHTML, /restarting the server if needed/);
  assert.deepEqual(app.calls, ['resume_stopped_server']);
  finishResume();
  await settle();
  assert.equal(app.getElement('#screen-g').hidden, false);
});

test('native probe errors are reported before browser fallback', async () => {
  const app = createInstaller({
    probe: Promise.reject(new Error('native probe failed')),
    fetch: async (url) => ({ ok: url.includes(':8005/'), status: 503 }),
    forceSetup: true,
  });
  await settle();

  assert.equal(app.errors.length, 1);
  assert.match(app.getElement('#toast').textContent, /Native service detection failed/);
  assert.equal(app.getElement('#screen-a').hidden, false);
  assert.match(app.getElement('#detectList').innerHTML, />running</);
});

test('a failed server restart is reported without blocking service detection', async () => {
  const app = createInstaller({
    resume: Promise.reject(new Error('restart failed')),
    probe: Promise.resolve(statuses),
  });
  await settle();

  assert.match(app.getElement('#toast').textContent, /restart failed/);
  assert.deepEqual(app.calls, ['resume_stopped_server', 'probe_services']);
  assert.equal(app.getElement('#screen-g').hidden, false);
});

test('sign-in startup is opt-in and uses the desktop setting', async () => {
  const markup = fs.readFileSync(path.join(__dirname, '..', 'desktop', 'dist', 'index.html'), 'utf8');
  const checkbox = markup.match(/<input\b[^>]*id="startOnBoot"[^>]*>/);
  assert.ok(checkbox);
  assert.doesNotMatch(checkbox[0], /\bchecked\b/);

  const app = createInstaller({ probe: Promise.resolve(statuses) });
  await settle();
  app.getElement('#gContinue').click();
  app.getElement('#hFinish').click();
  await settle();
  assert.ok(app.calls.includes('start_bundled_server'));
  assert.ok(!app.calls.includes('enable_desktop_autostart'));

  app.getElement('#startOnBoot').checked = true;
  app.getElement('#hFinish').click();
  await settle();
  assert.equal(app.calls.filter((command) => command === 'enable_desktop_autostart').length, 1);
  assert.ok(!app.calls.includes('register_autostart'));
});

test('a sign-in startup failure remains visible and prevents launch', async () => {
  const app = createInstaller({
    probe: Promise.resolve(statuses),
    autostart: () => Promise.reject(new Error('startup denied')),
  });
  await settle();
  app.getElement('#gContinue').click();
  app.getElement('#startOnBoot').checked = true;
  app.getElement('#hFinish').click();
  await settle();

  assert.match(app.getElement('#toast').textContent, /startup denied/);
  assert.ok(!app.calls.includes('start_bundled_server'));
});

test('server control saves external commands and reports failures', async () => {
  const controls = new Map();
  const calls = [];
  function element(id) {
    if (!controls.has(id)) controls.set(id, {
      value: '', hidden: false, disabled: false, textContent: '', listeners: {},
      classList: { toggle() {} },
      addEventListener(type, handler) { this.listeners[type] = handler; },
    });
    return controls.get(id);
  }
  const controlSource = fs.readFileSync(path.join(__dirname, '..', 'desktop', 'dist', 'server-control.js'), 'utf8');
  const context = vm.createContext({
    document: { getElementById: element },
    window: { __TAURI__: { core: { invoke: async (command, args) => {
      calls.push({ command, args });
      if (command === 'get_server_control') return { external: true, startCommand: 'start service', stopCommand: 'stop service' };
      throw new Error('settings are busy');
    } } } },
  });
  vm.runInContext(controlSource, context);
  await settle();
  assert.equal(element('controlMode').value, 'external');
  assert.equal(element('externalControls').hidden, false);
  await element('controlForm').listeners.submit({ preventDefault() {} });
  assert.equal(calls[1].command, 'save_server_control');
  assert.equal(calls[1].args.start, 'start service');
  assert.equal(calls[1].args.stop, 'stop service');
  assert.match(element('status').textContent, /settings are busy/);
  assert.equal(element('saveControl').disabled, false);
});
