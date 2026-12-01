// Loads frontend/static/app.js with a stub page and delivers old task responses late.
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('assert');

const elements = {};
function element(id) {
  const handlers = {};
  return {
    id, handlers, style: {}, textContent: '', innerHTML: '', value: '', files: [],
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener(type, fn) { handlers[type] = fn; },
    appendChild() {}, setAttribute() {}, removeAttribute() {}, getAttribute: () => null,
    querySelector: () => null, querySelectorAll: () => [], load() {}, pause() {}, click() {},
    scrollIntoView() {}, getContext: () => null, play: () => Promise.resolve(),
  };
}
const get = (id) => (elements[id] = elements[id] || element(id));
const ready = [];
const timers = new Map();
let timerId = 0;
const pending = [];          // unresolved fetches

const context = {
  console: { log() {}, debug() {}, error() {}, warn() {} },
  document: {
    getElementById: get, querySelector: () => null, querySelectorAll: () => [],
    createElement: () => element('new'),
    addEventListener(type, fn) { if (type === 'DOMContentLoaded') ready.push(fn); },
  },
  window: { addEventListener() {}, location: { protocol: 'http:', host: 'x' } },
  navigator: {},
  alert() {},
  URL: { createObjectURL: () => 'blob:x', revokeObjectURL() {} },
  FormData: class { append() {} },
  AbortController,
  setInterval(fn) { timers.set(++timerId, fn); return timerId; },
  clearInterval(id) { timers.delete(id); },
  setTimeout(fn) { fn(); return 0; },
  clearTimeout() {},
  requestAnimationFrame: () => 0,
  cancelAnimationFrame() {},
  fetch(url) {
    return new Promise((resolve) => pending.push({
      url, reply: (body) => resolve({ ok: true, status: 200, json: async () => body }),
    }));
  },
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(__dirname, '..', 'frontend', 'static', 'app.js'), 'utf8'), context);
ready.forEach((fn) => fn());

const flush = () => new Promise((r) => setImmediate(r));
async function answer(match, body) {
  await flush();
  const i = pending.findIndex((p) => p.url.includes(match));
  assert.ok(i >= 0, `no pending request for ${match}`);
  pending.splice(i, 1)[0].reply(body);
  await flush();
}
async function choose(name, taskId) {
  get('videoFileInput').handlers.change({ target: { files: [{ name, size: 100 }] } });
  await answer('/api/video/upload', { file_path: name, metadata: null });
  await answer('/api/video/analyze', { task_id: taskId });
}
function take(match) {
  const i = pending.findIndex((p) => p.url.includes(match));
  assert.ok(i >= 0, `no pending request for ${match}`);
  return pending.splice(i, 1)[0];
}
const tick = () => Array.from(timers.values()).forEach((fn) => { fn(); });
const speed = () => get('speedDisplayNumber').textContent;

(async () => {
  // 1. A status response of task A arrives after task B was chosen
  await choose('a.mp4', 'task-a');
  tick(); await flush();
  const lateStatus = take('analysis_status/task-a');
  await choose('b.mp4', 'task-b');
  const timersForB = timers.size;
  lateStatus.reply({ status: 'completed', progress_pct: 100, stage: 'old' });
  await flush();
  assert.ok(!pending.some((p) => p.url.includes('analysis_result/task-a')), 'old task result was requested');
  assert.strictEqual(timers.size, timersForB, 'old callback cleared the new timer');
  assert.notStrictEqual(get('progressStageText').textContent, 'old');

  // 2. A result response of task B arrives after task C was chosen
  tick(); await answer('analysis_status/task-b', { status: 'completed', progress_pct: 100 });
  const lateResult = take('analysis_result/task-b');
  await choose('c.mp4', 'task-c');
  lateResult.reply({ status: 'ESTIMATED', release_speed_kmh: 111.1 });
  await flush();
  assert.strictEqual(speed(), '--.-', 'old result was displayed');

  // 3. The current task is displayed, titled by its speed reference
  tick(); await answer('analysis_status/task-c', { status: 'completed', progress_pct: 100 });
  await answer('analysis_result/task-c', {
    status: 'ESTIMATED', release_speed_kmh: 99.0, uncertainty_kmh: 5,
    speed_label: 'Early-flight speed (first used observation)', release_time_sec: null,
  });
  assert.strictEqual(speed(), '99.0');
  assert.ok(get('speedTitleText').textContent.includes('Early-flight'));
  process.exit(0);
})().catch((e) => { console.error(e.stack || e); process.exit(1); });
