// popup.js — the popup: start and stop, the download, problems, settings. The words screen is
// popup_words.js. With ?action=import it is a tab of its own, as Chrome closes a popup when a
// folder is being chosen.

import { DEFAULT_CONFIG, LANGUAGES, STABILITY_STOPS, normalizeConfig, probeWebGpu, stabilityKnobs } from './engine_bridge.js';
import { DEFAULT_MODEL_BASE_URL, DEFAULT_MODEL_ID, MODELS, ModelCache } from './model_cache.js';
import { explain } from './problems.js';
import './japanese.js';

const $ = (id) => document.getElementById(id);
const { sure: isJapanese } = globalThis.__rubiyomiJapanese;
const IMPORTING = new URLSearchParams(location.search).get('action') === 'import';
const SWITCHES = ['spkChange', 'musicFilter', 'cleanMode', 'liveCaption', 'pauseOnWord'];
const STARTED_KEY = 'startedOnce'; // what happens with the sound is said before the first Start
const cache = new ModelCache();

let config = normalizeConfig(DEFAULT_CONFIG);
let gpu = null;
let state = { state: 'idle', activeTabId: null, currentTab: null, progress: null, error: null, lastLatencyMs: null };

const mb = (bytes) => Math.round(bytes / 1e6);

/** Shows home, words, settings, about or the terminal command. */
export function show(screen) {
  document.body.dataset.screen = screen;
  scrollTo(0, 0);
}

export async function ask(message) {
  try {
    return (await chrome.runtime.sendMessage(message)) ?? { ok: false, error: 'no answer' };
  } catch (e) {
    return { ok: false, error: e.message };
  }
}

// ---- the first screen ----------------------------------------------------------------------

function downloading() {
  const p = state.progress;
  return state.state === 'downloading' && (p ? !p.fromCache : state.activeTabId == null);
}

function problem() {
  if (state.error) return explain(state.error);
  if (gpu && !gpu.works) return explain('WebGPU');
  if (!state.currentTab || state.currentTab.restricted) return explain('No active browser tab');
  return null;
}

function home() {
  if (downloading()) return 'downloading';
  if (['starting', 'loading', 'downloading'].includes(state.state)) return 'starting';
  if (state.state === 'running') return state.currentTab?.id === state.activeTabId ? 'running' : 'elsewhere';
  const p = problem();
  if (!p) return 'ready';
  return p.gpu && (navigator.userAgentData?.platform ?? navigator.platform).startsWith('Linux') ? 'linux' : 'problem';
}

function render() {
  const now = home();
  document.body.dataset.home = now;
  $('tabTitle').textContent = state.currentTab?.title || state.currentTab?.url || '';
  if (now === 'problem') {
    const p = problem();
    $('problemTitle').textContent = p.title;
    $('problemText').textContent = p.text;
  }
  if (now === 'downloading') {
    const { bytesLoaded = 0, bytesTotal = MODELS[DEFAULT_MODEL_ID].approxBytes, mbPerSec = 0 } = state.progress || {};
    $('downloadNote').textContent = state.activeTabId == null
      ? 'This happens only once. You can start subtitles when it finishes.'
      : 'This happens only once. Your subtitles will start automatically when it finishes.';
    bar($('downloadSize').closest('div').previousElementSibling, bytesLoaded, bytesTotal);
    $('downloadSize').textContent = `${mb(bytesLoaded)} of ${mb(bytesTotal)} MB`;
    $('downloadSpeed').textContent = mbPerSec > 0 ? `${Math.max(1, Math.round(mbPerSec * 1.048576))} MB/s` : '';
  }
  if (now === 'elsewhere') {
    $('otherSite').textContent = state.captured?.site || '';
    $('otherTitle').textContent = state.captured?.title || '';
    $('moveBtn').hidden = !state.currentTab || state.currentTab.restricted;
  }
  $('label').hidden = !page?.label;
  $('label').lastElementChild.textContent = page?.label || '';
  $('noAhead').hidden = !page?.isProtected;
  $('delay').hidden = now !== 'running' || page?.label !== 'Live' || state.lastLatencyMs == null;
  $('delay').textContent = `Delay of live subtitles: ${Math.round(state.lastLatencyMs)} ms`;
}

function bar(el, done, all) {
  el.setAttribute('aria-valuemax', mb(all));
  el.setAttribute('aria-valuenow', mb(done));
  el.firstElementChild.style.width = `${all ? Math.min(100, (done / all) * 100) : 0}%`;
}

// The subtitle on the page and what its bar says, asked from its tab: with look-ahead only the
// page knows which line is due.
let page = null;
let silent = 0; // times the page has not answered
async function showLine() {
  const now = document.body.dataset.home;
  if (now !== 'running') {
    page = null;
    return;
  }
  page = await chrome.tabs.sendMessage(state.activeTabId, { type: 'OVERLAY_LINE' }).catch(() => null);
  render();
  silent = page ? 0 : silent + 1;
  const p = $('lineNow');
  if (!page?.parts?.length) {
    // A page that has just loaded gets its subtitles in a moment (background.js).
    if (silent >= 4) p.replaceChildren();
    if (!p.childElementCount) {
      p.className = 'small';
      p.textContent = silent >= 4 ? 'Subtitles cannot be shown on this page' : 'Waiting for speech';
    }
    return;
  }
  const line = page;
  p.className = '';
  p.lang = config.lang !== 'auto' ? config.lang : isJapanese(line.parts.map(([text]) => text).join(''), 'auto') ? 'ja' : '';
  p.replaceChildren(...line.parts.map(([text, word]) => {
    const span = document.createElement('span');
    span.textContent = text;
    if (word) span.dataset.state = word;
    return span;
  }));
}

async function refresh() {
  const r = await ask({ type: 'GET_STATE' });
  if (r.ok) {
    state = { ...state, ...r };
    config = normalizeConfig(r.config || DEFAULT_CONFIG);
  }
  renderConfig();
  render();
}

// Another tab goes on by itself: its page and title are asked again.
async function followOther() {
  if (document.body.dataset.home !== 'elsewhere') return;
  const r = await ask({ type: 'GET_STATE' });
  if (r.ok) state = { ...state, ...r };
  render();
}

async function start() {
  await chrome.storage.local.set({ [STARTED_KEY]: true });
  $('soundNote').hidden = true;
  state.error = null;
  state.state = 'starting';
  render();
  const r = await ask({ type: 'START_CAPTURE', config });
  await refresh();
  if (!r.ok && r.error && !/^cancelled/i.test(r.error)) {
    state.error = r.error;
    render();
  }
}

async function stop() {
  await ask({ type: downloading() && state.activeTabId == null ? 'CANCEL_DOWNLOAD' : 'STOP_CAPTURE' });
  await refresh();
  await renderModel();
}

// ---- settings --------------------------------------------------------------------------------

function renderConfig() {
  document.body.dataset.lang = config.lang;
  $('langSelect').value = config.lang;
  const { stability } = stabilityKnobs(config.stability);
  $('stabilitySlider').value = stability;
  stabilityLabel();
  for (const id of SWITCHES) $(id).setAttribute('aria-checked', Boolean(config[id]));
  if (document.activeElement !== $('baseUrlInput')) $('baseUrlInput').value = config.modelBaseUrl;
  $('defaultUrlBtn').setAttribute('aria-pressed', config.modelBaseUrl === DEFAULT_MODEL_BASE_URL);
}

function stabilityLabel() {
  const { stability } = stabilityKnobs($('stabilitySlider').value);
  $('stabilityLabel').textContent = STABILITY_STOPS.find((s) => s.at === stability).label;
}

async function saveConfig(partial) {
  config = normalizeConfig({ ...config, ...partial });
  renderConfig();
  await ask({ type: 'UPDATE_CONFIG', config });
}

async function renderModel() {
  // Stored, the model is a little smaller than its download. The user sees one size: the download's.
  const { approxBytes } = MODELS[DEFAULT_MODEL_ID];
  const size = mb(approxBytes);
  const button = $('downloadBtn');
  try {
    const m = await cache.getModelStatus(DEFAULT_MODEL_ID);
    const busy = downloading();
    $('modelStatus').textContent = busy
      ? `Downloading, ${$('downloadSize').textContent}`
      : m.ready ? `Ready, ${size} MB` : m.partial ? `Partly downloaded, ${mb((m.bytes / m.expectedBytes) * approxBytes)} MB` : `Not downloaded, ${size} MB`;
    button.hidden = m.ready;
    button.textContent = busy ? 'Cancel' : m.partial ? 'Continue' : 'Download';
    $('removeBtn').hidden = busy || !m.bytes;
  } catch {
    $('modelStatus').textContent = 'Chrome does not let the extension store files';
    button.hidden = $('removeBtn').hidden = true;
  }
}

async function download() {
  if (downloading()) return stop();
  state = { ...state, state: 'downloading', progress: null, error: null };
  render();
  await renderModel();
  const r = await ask({ type: 'PREFETCH_MODEL', baseUrl: config.modelBaseUrl });
  await refresh();
  if (!r.ok && !r.cancelled && r.error) {
    state.error = r.error;
    render();
    show('home');
  }
  await renderModel();
}

async function renderGpu() {
  gpu = await probeWebGpu().catch((e) => ({ available: false, summary: e.message }));
  // Chrome can offer WebGPU without the graphics card: far too slow for subtitles.
  gpu.works = gpu.available && !gpu.adapter.isFallbackAdapter;
  $('gpuState').textContent = gpu.works ? 'Working' : 'Not working';
  $('gpuInfo').textContent = [gpu.summary, gpu.diagnostics].filter(Boolean).join('. ');
  render();
}

async function saveUrl(url) {
  const ok = /^https?:$/.test(URL.canParse(url) ? new URL(url).protocol : '');
  $('urlError').hidden = ok;
  $('urlError').textContent = 'Enter an address that starts with https:// or http://';
  if (!ok) return;
  $('baseUrlInput').value = url;
  await saveConfig({ modelBaseUrl: url });
}

// ---- the model from a folder -------------------------------------------------------------------

async function importScreen() {
  const file = (await (await fetch('model.json')).json()).gguf.file;
  const note = $('importNote');
  note.textContent = `Choose the folder with the file ${file}. It will be checked and copied into Chrome.`;

  async function load(source) {
    const progress = $('importProgress');
    note.className = 'small';
    note.textContent = 'Checking and copying the file. This takes a few seconds.';
    progress.hidden = false;
    $('chooseBtn').disabled = true;
    try {
      await cache.importLocalFolder(DEFAULT_MODEL_ID, source, { onProgress: (p) => bar(progress.firstElementChild, p.bytesLoaded, p.bytesTotal) });
      note.textContent = 'The speech model is ready. You can close this tab.';
      $('chooseBtn').hidden = true;
    } catch (e) {
      note.className = 'small bad';
      note.textContent = /^No /.test(e.message)
        ? `The file ${file} is not in this folder.`
        : /mismatch|GGUF/i.test(e.message)
          ? 'The file is damaged or another version. Download it again.'
          : `The file could not be loaded. Chrome said: ${e.message}`;
    }
    progress.hidden = true;
    $('chooseBtn').disabled = false;
  }

  $('chooseBtn').addEventListener('click', async () => {
    if (!window.showDirectoryPicker) return $('folderFileInput').click();
    const folder = await window.showDirectoryPicker({ mode: 'read' }).catch((e) => (e.name === 'AbortError' ? null : e));
    if (folder instanceof Error) $('folderFileInput').click();
    else if (folder) await load(folder);
  });
  $('folderFileInput').addEventListener('change', () => {
    if ($('folderFileInput').files.length) void load($('folderFileInput').files);
  });
}

// ------------------------------------------------------------------------------------------------

async function init() {
  if (IMPORTING) {
    document.body.classList.add('tab');
    show('import');
    return importScreen();
  }
  $('langSelect').append(...LANGUAGES.map((l) => new Option(l.name, l.code)));

  $('soundNote').hidden = Boolean((await chrome.storage.local.get(STARTED_KEY))[STARTED_KEY]);
  $('startBtn').addEventListener('click', start);
  $('moveBtn').addEventListener('click', start);
  $('goBtn').addEventListener('click', async () => {
    const tab = await chrome.tabs.update(state.activeTabId, { active: true }).catch(() => null);
    if (tab) await chrome.windows.update(tab.windowId, { focused: true });
    window.close();
  });
  $('retryBtn').addEventListener('click', async () => {
    await renderGpu();
    if (gpu.works && state.currentTab && !state.currentTab.restricted) return start();
    await refresh();
  });
  for (const b of document.querySelectorAll('.stop')) b.addEventListener('click', stop);
  $('toSettings').addEventListener('click', () => show('settings'));
  $('toAbout').addEventListener('click', () => show('about'));
  for (const b of document.querySelectorAll('.back')) b.addEventListener('click', () => show(document.body.dataset.screen === 'about' ? 'settings' : 'home'));

  // WebGPU on Linux: Chrome's own setting, or a command.
  for (const b of document.querySelectorAll('[data-flag]')) b.addEventListener('click', () => chrome.tabs.create({ url: `chrome://flags/#${b.dataset.flag}` }));
  $('toCommand').addEventListener('click', () => show('terminal'));
  const choices = [...document.querySelectorAll('[data-command]')];
  const choose = (chosen) => {
    for (const c of choices) c.setAttribute('aria-pressed', c === chosen);
    $('command').textContent = `${chosen.dataset.command} \\\n  --enable-features=Vulkan`;
    document.querySelector('[data-copy="command"]').textContent = 'Copy';
  };
  for (const c of choices) c.addEventListener('click', () => choose(c));
  choose(choices[0]);
  for (const b of document.querySelectorAll('[data-copy]')) b.addEventListener('click', async () => {
    await navigator.clipboard.writeText($(b.dataset.copy).textContent);
    b.textContent = 'Copied';
  });

  $('langSelect').addEventListener('change', () => saveConfig({ lang: $('langSelect').value }));
  $('stabilitySlider').addEventListener('input', stabilityLabel);
  $('stabilitySlider').addEventListener('change', () => saveConfig(stabilityKnobs($('stabilitySlider').value)));
  for (const id of SWITCHES) $(id).addEventListener('click', () => saveConfig({ [id]: !config[id] }));
  $('downloadBtn').addEventListener('click', download);
  $('removeBtn').addEventListener('click', async () => {
    await cache.clearAllCache();
    await ask({ type: 'CLEAR_CACHE' });
    await renderModel();
  });
  $('importBtn').addEventListener('click', async () => {
    await chrome.tabs.create({ url: chrome.runtime.getURL('popup.html?action=import') });
    window.close();
  });
  $('saveUrlBtn').addEventListener('click', () => saveUrl($('baseUrlInput').value.trim()));
  $('defaultUrlBtn').addEventListener('click', () => saveUrl(DEFAULT_MODEL_BASE_URL));

  chrome.runtime.onMessage.addListener((msg) => {
    if (msg?.type === 'STATUS_UPDATE') {
      const before = state.state;
      for (const k of ['state', 'progress', 'error']) if (msg[k] !== undefined) state[k] = msg[k];
      if (msg.tabId !== undefined) state.activeTabId = msg.tabId; // the start answers only when it has finished
      render();
      if (downloading() || before !== state.state) void renderModel();
    } else if (msg?.type === 'SUBTITLE_UPDATE' && Number.isFinite(msg.latencyMs)) {
      state.lastLatencyMs = msg.latencyMs;
      render();
    }
  });

  await Promise.all([refresh(), renderGpu()]);
  await renderModel();
  setInterval(showLine, 250);
  setInterval(followOther, 1000);
}

void init();
