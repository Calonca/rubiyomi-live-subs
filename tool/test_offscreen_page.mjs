// The offscreen page (sound, speech engine) is closed a minute after Stop, never while something
// uses it, and a start at the moment it closes opens a new one (offscreen_page.js, background.js).
//
//     node tool/test_offscreen_page.mjs        no browser, no model, no build
//
// The service worker is the real one, background.js. Chrome and the offscreen page are stand-ins:
// opening and closing take 50 ms, and the page counts its minute with whenIdle, as offscreen.js does.
// So is the word finder's WebAssembly, which only tool/build.sh makes: nothing here looks up a word.
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { mock } from 'node:test';

const NO_WORDS = 'export default async () => { throw new Error("this test has no word finder"); };';
registerHooks({
  resolve: (name, context, next) => (name.endsWith('/vendor/words/words_wasm.js')
    ? { url: `data:text/javascript,${encodeURIComponent(NO_WORDS)}`, shortCircuit: true }
    : next(name, context)),
});

mock.timers.enable({ apis: ['setTimeout'] });
const flush = async () => { for (let i = 0; i < 60; i++) await Promise.resolve(); };
async function pass(ms) {
  for (let t = 0; t < ms; t += 10) { mock.timers.tick(10); await flush(); }
}
const after = (ms) => new Promise((r) => { setTimeout(r, ms); });

const { closeOffscreenPage, whenIdle, withOffscreenPage } = await import('../extension/offscreen_page.js');

let page = null;       // the open offscreen page
let opening = false;
let closing = false;
const seen = [];       // 'open', 'close' and the messages the page got
let startTakes = 500;  // ms until the engine runs
let listener = null;
const event = { addListener() {} };
const area = () => {
  const kept = {};
  return { get: async (k) => (k in kept ? { [k]: kept[k] } : {}), set: async (o) => { Object.assign(kept, o); }, remove: async (k) => { delete kept[k]; } };
};
const tellWorker = (msg, sender = {}) => new Promise((r) => { if (!listener(msg, sender, r)) r(undefined); });

function newPage() {
  let sound = false;
  const track = whenIdle({ busy: () => sound, tell: () => { if (page === self) tellWorker({ type: 'PAGE_IDLE' }); } });
  const self = {
    get: (msg) => track(async () => {
      if (msg.type !== 'OFFSCREEN_WORDS_WARM') seen.push(msg.type.slice('OFFSCREEN_'.length));
      if (msg.type === 'OFFSCREEN_START') { sound = true; await after(startTakes); tellWorker({ type: 'STATUS_UPDATE', state: 'running' }); }
      if (msg.type === 'OFFSCREEN_STOP') sound = false;
      if (msg.type === 'OFFSCREEN_PREFETCH_MODEL') await after(300_000);
      return { ok: true };
    }),
  };
  return self;
}

globalThis.chrome = {
  runtime: {
    getURL: (p) => `chrome-extension://x/${p}`,
    getContexts: async () => (page || opening ? [{}] : []), // Chrome lists the page before its scripts run
    sendMessage: async (msg) => {
      if (!page) throw new Error('Receiving end does not exist');
      return page.get(msg);
    },
    onMessage: { addListener: (f) => { listener = f; } },
    onInstalled: event,
    onStartup: event,
  },
  offscreen: {
    async createDocument() {
      if (page || opening) throw new Error('Only a single offscreen document may be created.');
      opening = true;
      await after(50);
      opening = false;
      assert(!page, 'two offscreen pages');
      page = newPage();
      seen.push('open');
    },
    async closeDocument() {
      if (!page) throw new Error('No current offscreen document.');
      closing = true;
      await after(50);
      page = null;
      closing = false;
      seen.push('close');
    },
  },
  tabCapture: { getMediaStreamId: async () => 'stream' },
  tabs: { get: async (id) => ({ id, url: 'https://example.com/' }), query: async () => [], sendMessage: async () => {}, onRemoved: event, onUpdated: event, onActivated: event },
  windows: { onBoundsChanged: event, onRemoved: event, onFocusChanged: event },
  scripting: { insertCSS: async () => {}, executeScript: async () => {}, getRegisteredContentScripts: async () => [{}] },
  action: { setBadgeText: async () => {}, setBadgeBackgroundColor: async () => {} },
  storage: { local: area(), session: area(), onChanged: event },
  permissions: { onAdded: event, onRemoved: event, contains: async () => false },
};
await import('../extension/background.js');
await flush();

const start = (tabId = 1) => tellWorker({ type: 'START_CAPTURE', tabId });
const stop = () => tellWorker({ type: 'STOP_CAPTURE' });
async function done(promise, ms) { let r; promise.then((x) => { r = x; }); await pass(ms); return r; }
const since = () => seen.splice(0);

// A minute after Stop the page closes, not before, and never while the subtitles run.
assert.equal((await done(start(), 1000)).ok, true);
await pass(200_000);
assert.ok(page, 'closed while the subtitles ran');
await done(stop(), 100);
await pass(59_000);
assert.ok(page, 'closed too soon');
await pass(1_500);
assert.equal(page, null, 'still open a minute after Stop');
assert.deepEqual(since(), ['open', 'START', 'STOP', 'close']);
console.log('ok   closed a minute after Stop');

// Start after that opens a new page.
assert.equal((await done(start(), 1000)).ok, true);
assert.deepEqual(since(), ['open', 'START']);

// Start again within the minute: the page stays, and the old minute does not count.
await done(stop(), 100);
await pass(58_000);
assert.equal((await done(start(), 1000)).ok, true);
await pass(120_000);
assert.deepEqual(since(), ['STOP', 'START']);
console.log('ok   Start within the minute');

// Start in another tab: the subtitles go there, the page stays.
assert.equal((await done(start(2), 1000)).ok, true);
await pass(120_000);
assert.deepEqual(since(), ['STOP', 'START']);
console.log('ok   Start in another tab');

// Start around the moment of closing, 10 ms apart: always one page, and no start is lost.
let duringClose = 0;
for (let ms = -150; ms <= 150; ms += 10) {
  await done(stop(), 0);
  await pass(60_000 + ms);
  if (closing) duringClose++;
  const r = await done(start(), 1000);
  assert.equal(r?.ok, true, `start ${ms} ms from the closing: ${JSON.stringify(r)}`);
  assert.ok(page);
  const s = since();
  assert.equal(s.filter((x) => x === 'START').length, 1);
  assert.equal(s.at(-1), 'START', s.join());
}
assert.ok(duringClose > 0, 'no start came while the page closed');
console.log(`ok   Start at the moment of closing (${duringClose} while it closed)`);

// The page says that its minute is over while a start is under way or done: the start wins.
for (let ms = 0; ms <= 60; ms += 10) {
  await done(stop(), 100);
  const starting = start();
  await pass(ms);
  tellWorker({ type: 'PAGE_IDLE' });
  assert.equal((await done(starting, 1000)).ok, true);
  assert.ok(page);
}
since();
tellWorker({ type: 'PAGE_IDLE' });
await pass(1000);
assert.deepEqual(since(), []);
console.log('ok   Start crosses the message that the minute is over');

// A slow start (first download) longer than a minute, then a download without subtitles.
await done(stop(), 100);
startTakes = 200_000;
assert.equal((await done(start(), 201_000)).ok, true);
await done(stop(), 100);
assert.deepEqual(since(), ['STOP', 'START', 'STOP']);
assert.equal((await done(tellWorker({ type: 'PREFETCH_MODEL' }), 301_000)).ok, true);
assert.deepEqual(since(), ['PREFETCH_MODEL']);
await pass(61_000);
assert.deepEqual(since(), ['close']);
console.log('ok   a download longer than a minute');

// Two pieces of work at once, the second while the page opens for the first: both reach it.
for (const ms of [10, 20, 40]) {
  const first = done(tellWorker({ type: 'CLEAR_CACHE' }), 1000);
  await pass(ms);
  const second = await done(tellWorker({ type: 'CLEAR_CACHE' }), 1000);
  assert.deepEqual([await first, second], [{ ok: true }, { ok: true }], `${ms} ms after the first`);
  assert.deepEqual(since(), ['open', 'CLEAR_CACHE', 'CLEAR_CACHE']);
  await pass(61_000);
  assert.deepEqual(since(), ['close']);
}
console.log('ok   work while the page opens');

// Without a page: Stop and settings do not open one.
assert.equal((await done(stop(), 100)).ok, true);
assert.equal((await done(tellWorker({ type: 'UPDATE_CONFIG', config: { lang: 'ja' } }), 100)).ok, true);
assert.equal((await done(tellWorker({ type: 'CANCEL_DOWNLOAD' }), 100)).ok, true);
assert.deepEqual(since(), []);
console.log('ok   nothing opens the page without need');

// Each guard on its own: work keeps the page open, and a busy page does not say that it is idle.
await done(withOffscreenPage(async () => { void closeOffscreenPage(); await after(1000); assert.ok(page, 'closed during work'); return true; }), 2000)
  .then((r) => assert.equal(r, true));
let busy = true;
let told = 0;
whenIdle({ ms: 1000, busy: () => busy, tell: () => { told++; } });
await pass(5000);
assert.equal(told, 0);
busy = false;
await pass(1000);
assert.equal(told, 1);
console.log('ok   each guard on its own');
