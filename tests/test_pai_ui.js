const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const source = fs.readFileSync('static/app.js', 'utf8');
const routing = source.slice(source.indexOf('async function executePaiRoute'), source.indexOf('// Pull model'));
const choices = { hidden: true };
const input = { files: [] };
const calls = [];
let response = { route: '3d_choice' };
const context = {
  paiPending: null,
  els: { message: { value: 'A red castle' }, model: { value: 'local' }, submit: { disabled: false } },
  document: { getElementById: (id) => id === 'paiChoices' ? choices : input },
  fetch: async (_url, options) => {
    calls.push(JSON.parse(options.body));
    return { ok: true, json: async () => response };
  },
  setGenStatus: () => {},
  addMessage: () => {},
  sendChat: async (route) => calls.push({ executed: route, prompt: context.els.message.value }),
  generateText3D: async () => calls.push({ executed: 'text3d', prompt: context.els.message.value }),
};
vm.createContext(context);
vm.runInContext(routing, context);

(async () => {
  await context.routePai();
  assert.equal(choices.hidden, false);
  assert.equal(context.paiPending.prompt, 'A red castle');
  await context.executePaiRoute('text3d', context.paiPending.prompt);
  assert.deepEqual(calls[1], { executed: 'text3d', prompt: 'A red castle' });

  context.els.message.value = 'Original request';
  response = { route: 'clarify', question: 'What kind?' };
  await context.routePai();
  context.els.message.value = 'A chat response';
  response = { route: 'chat' };
  await context.routePai();
  assert.equal(calls[3].prompt, 'Original request');
  assert.equal(calls[3].clarification, 'A chat response');
  assert.equal(calls[4].prompt, 'Original request\n\nClarification: A chat response');
  console.log('PAI UI routing tests passed');
})().catch((error) => { console.error(error); process.exitCode = 1; });
