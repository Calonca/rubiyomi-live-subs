/**
 * background.js — service worker of Rubiyomi Live Subs.
 *
 * Responsibilities:
 *   - Handles START_CAPTURE / STOP_CAPTURE / GET_STATE / UPDATE_CONFIG / PREFETCH_MODEL / CLEAR_CACHE
 *   - Captures active tab mediaStreamId via chrome.tabCapture.getMediaStreamId
 *   - Injects content.js + overlay.css idempotently into the target tab via chrome.scripting
 *   - Manages single-flight MV3 Offscreen Document (offscreen.html) for audio & WebGPU engine
 *   - Relays SUBTITLE_UPDATE and STATUS_UPDATE from offscreen -> target tab & popup
 *   - Stops capture cleanly when the captured tab closes
 */

import { DEFAULT_CONFIG, normalizeConfig } from './engine_bridge.js';
import { pageFullscreen } from './fullscreen.js';
import { DEFAULT_MODEL_ID } from './model_cache.js';
import { explain } from './problems.js';
import { onWords, stampWords, wordSettings } from './words/service.js';

const spokenLang = async () => (await loadConfig()).lang;

// Caption messages with words get their card states before they go to the page, in order.
let captionChain = Promise.resolve();
// Whether the subtitles since the last start had Japanese lines. Kept for the next start.
const HEARD_KEY = 'heardJapanese';
let heardJapanese = false;
function sendCaption(tabId, msg) {
  if (msg.words && !heardJapanese) {
    heardJapanese = true;
    chrome.storage.local.set({ [HEARD_KEY]: true }).catch(() => {});
  }
  if (!msg.words) {
    captionChain = captionChain.then(() => sendToTabSafe(tabId, msg));
    return;
  }
  captionChain = captionChain
    .then(() => stampWords(msg, { offscreen: toOffscreen, lang: spokenLang, tab: tabId, send: (m) => sendToTabSafe(tabId, m) }))
    .then((m) => sendToTabSafe(tabId, m), () => sendToTabSafe(tabId, msg));
}

const STORAGE_CONFIG_KEY = 'asrConfig';
const SESSION_STATE_KEY = 'asrLiveSession';
const OFFSCREEN_PATH = 'offscreen.html';

const RESTRICTED_PREFIXES = [
  'chrome://',
  'chrome-extension://',
  'edge://',
  'about:',
  'view-source:',
  'devtools://',
  'https://chrome.google.com/webstore',
  'https://chromewebstore.google.com',
];

let offscreenCreatePromise = null;

const liveState = {
  state: 'idle', // idle | starting | downloading | loading | running | error
  activeTabId: null,
  progress: null,
  cachedModels: null,
  cacheBytes: null,
  gpuInfo: null,
  error: null,
  lastLatencyMs: null,
  lastRtf: null,
  isSpeech: false,
  vadProb: 0,
};

// An error as the page shows it.
function forPage(error) {
  if (!error) return null;
  const { title, text } = explain(error);
  return `${title}. ${text}`;
}

async function saveSessionState() {
  try {
    if (chrome.storage?.session) {
      await chrome.storage.session.set({
        [SESSION_STATE_KEY]: {
          state: liveState.state,
          activeTabId: liveState.activeTabId,
          error: liveState.error,
          gpuInfo: liveState.gpuInfo,
        },
      });
    }
  } catch { /* ignore */ }
}

async function restoreSessionState() {
  try {
    if (chrome.storage?.session) {
      const data = await chrome.storage.session.get(SESSION_STATE_KEY);
      const saved = data?.[SESSION_STATE_KEY];
      if (saved) {
        liveState.state = saved.state || 'idle';
        liveState.activeTabId = saved.activeTabId ?? null;
        liveState.error = saved.error || null;
        liveState.gpuInfo = saved.gpuInfo || null;
      }
    }
  } catch { /* ignore */ }
}

async function loadConfig() {
  try {
    const stored = (await chrome.storage.local.get(STORAGE_CONFIG_KEY))?.[STORAGE_CONFIG_KEY];
    return normalizeConfig(stored || DEFAULT_CONFIG);
  } catch {
    return normalizeConfig(DEFAULT_CONFIG);
  }
}

async function saveConfig(partial) {
  const prev = await loadConfig();
  const next = normalizeConfig({ ...prev, ...partial });
  await chrome.storage.local.set({ [STORAGE_CONFIG_KEY]: next });
  return next;
}

// The mark on the toolbar icon, only for the tab with the subtitles.
const BADGES = {
  running: ['ON', '#e8a33d'],
  starting: ['...', '#b8ae9f'],
  loading: ['...', '#b8ae9f'],
  downloading: ['...', '#b8ae9f'],
  error: ['ERR', '#ffb4a6'],
};
function updateBadge(state, tabId = liveState.activeTabId) {
  if (tabId == null) return;
  const [text, color] = BADGES[state] || [''];
  const closed = () => {};
  chrome.action.setBadgeText({ tabId, text }).catch(closed);
  if (color) chrome.action.setBadgeBackgroundColor({ tabId, color }).catch(closed);
}

async function hasOffscreenDocument() {
  const url = chrome.runtime.getURL(OFFSCREEN_PATH);
  if (typeof chrome.runtime.getContexts === 'function') {
    const contexts = await chrome.runtime.getContexts({
      contextTypes: ['OFFSCREEN_DOCUMENT'],
      documentUrls: [url],
    });
    return contexts.length > 0;
  }
  if (typeof self.clients?.matchAll === 'function') {
    const matched = await self.clients.matchAll();
    return matched.some((c) => c.url === url);
  }
  return false;
}

async function ensureOffscreenDocument() {
  if (await hasOffscreenDocument()) return;
  if (offscreenCreatePromise) {
    await offscreenCreatePromise;
    return;
  }
  offscreenCreatePromise = chrome.offscreen.createDocument({
    url: OFFSCREEN_PATH,
    reasons: ['USER_MEDIA', 'AUDIO_PLAYBACK'],
    justification:
      'Capture active tab audio for local WebGPU/WASM live speech recognition while preserving tab audio playback.',
  });
  try {
    await offscreenCreatePromise;
  } catch (err) {
    // Handle race if another call already created the document
    if (!(await hasOffscreenDocument())) throw err;
  } finally {
    offscreenCreatePromise = null;
  }
}

function isRestrictedUrl(url) {
  if (!url) return true;
  return RESTRICTED_PREFIXES.some((p) => url.startsWith(p));
}

async function injectOverlayIntoTab(tabId) {
  try {
    await chrome.scripting.insertCSS({
      target: { tabId },
      files: ['overlay.css'],
    });
  } catch {
    // overlay.css is also loaded inside Shadow DOM by content.js
  }
  await chrome.scripting.executeScript({
    target: { tabId },
    files: ['japanese.js', 'words_ui.js', 'subs_cache.js', 'ahead_tap.js', 'ahead_file.js', 'content.js'],
  });
  // Look-ahead: copy what the site's player buffers ahead (MSE), in the page's own world.
  try {
    await chrome.scripting.executeScript({ target: { tabId }, files: ['ahead_hook.js'], world: 'MAIN' });
  } catch { /* the page refuses: captions stay live */ }
}

// Look-ahead hook (ahead_hook.js) on YouTube from document start, dormant until captions
// start: then it hands over the audio the player had already buffered, so look-ahead begins at
// once instead of at the player's next download. Other sites get it injected at Start.
const AHEAD_HOOK_ID = 'rubiyomi-ahead-hook';
async function registerAheadHook() {
  try {
    const have = await chrome.scripting.getRegisteredContentScripts({ ids: [AHEAD_HOOK_ID] });
    if (have.length) return;
    await chrome.scripting.registerContentScripts([{
      id: AHEAD_HOOK_ID,
      js: ['ahead_hook.js'],
      matches: ['https://*.youtube.com/*'],
      runAt: 'document_start',
      world: 'MAIN',
      allFrames: false,
      persistAcrossSessions: true,
    }]);
  } catch { /* look-ahead then starts with the player's next download */ }
}
chrome.runtime.onInstalled.addListener(registerAheadHook);
chrome.runtime.onStartup.addListener(registerAheadHook);
registerAheadHook();
// Left over from a setting that is gone.
chrome.runtime.onInstalled.addListener(() => chrome.storage.local.remove('subsOffsetMs'));

async function sendToTabSafe(tabId, msg) {
  if (tabId == null) return;
  try {
    await chrome.tabs.sendMessage(tabId, msg);
  } catch {
    // Tab closed or content script not yet ready
  }
}

async function resolveTargetTab(explicitTabId) {
  if (Number.isInteger(explicitTabId)) {
    return chrome.tabs.get(explicitTabId);
  }
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  return tabs[0] || null;
}

async function startFailed(tabId, error) {
  liveState.state = 'error';
  liveState.activeTabId = tabId;
  liveState.error = error;
  updateBadge('error');
  await saveSessionState();
  return { ok: false, error };
}

async function handleStartCapture(msg) {
  const tab = await resolveTargetTab(msg.tabId);
  if (!tab || !Number.isInteger(tab.id)) {
    return { ok: false, error: 'No active browser tab found.' };
  }
  if (isRestrictedUrl(tab.url)) {
    return {
      ok: false,
      error: 'Chrome restricts capturing system pages (chrome://, Web Store). Switch to a normal tab with audio or video.',
    };
  }

  // Stop any previously captured tab cleanly
  if (liveState.activeTabId !== null && liveState.activeTabId !== tab.id) {
    await handleStopCapture();
  }

  const config = msg.config ? await saveConfig(msg.config) : await loadConfig();
  const before = (await chrome.storage.local.get(HEARD_KEY).catch(() => ({})))[HEARD_KEY];

  let streamId;
  try {
    streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
  } catch (err) {
    return startFailed(tab.id, `Could not capture tab audio: ${err?.message || String(err)}`);
  }

  try {
    await injectOverlayIntoTab(tab.id);
  } catch (err) {
    return startFailed(tab.id, `Could not inject subtitle overlay into tab: ${err?.message || String(err)}`);
  }

  await ensureOffscreenDocument();

  liveState.activeTabId = tab.id;
  liveState.state = 'starting';
  liveState.error = null;
  liveState.progress = null;
  updateBadge('starting');
  await saveSessionState();

  await sendToTabSafe(tab.id, {
    type: 'OVERLAY_SHOW',
    state: 'starting',
    config,
  });

  const resp = await chrome.runtime.sendMessage({
    type: 'OFFSCREEN_START',
    tabId: tab.id,
    streamId,
    config,
  });

  // By a stop or by a newer start: those set the state.
  if (/^cancelled/i.test(resp?.error)) return resp;
  if (!resp?.ok) {
    liveState.state = 'error';
    liveState.error = resp?.error || 'Failed to start live engine';
    updateBadge('error');
    await sendToTabSafe(tab.id, {
      type: 'STATUS_UPDATE',
      state: 'error',
      error: forPage(liveState.error),
    });
    await saveSessionState();
    return { ok: false, error: liveState.error };
  }

  if (before) await chrome.storage.local.remove(HEARD_KEY).catch(() => {});
  heardJapanese = false;

  // Japanese subtitles get their words: the dictionaries are unpacked and loaded now, ahead
  // of the first line.
  // (With jpdb.io or jiten.moe too: lines are drawn with the offline words first.)
  // On "Automatic" only if the subtitles before had Japanese lines; otherwise the first Japanese
  // line does it (offscreen.js).
  if (config.lang === 'ja' || (config.lang === 'auto' && before)) {
    chrome.runtime.sendMessage({ type: 'OFFSCREEN_WORDS_WARM' }).catch(() => {});
  }

  return { ok: true, tabId: tab.id };
}

async function toOffscreen(msg, create = true) {
  if (create) await ensureOffscreenDocument();
  else if (!(await hasOffscreenDocument())) return null;
  return chrome.runtime.sendMessage(msg);
}

async function handleStopCapture() {
  const prevTabId = liveState.activeTabId;
  if (await hasOffscreenDocument()) {
    try {
      await chrome.runtime.sendMessage({ type: 'OFFSCREEN_STOP' });
    } catch { /* ignore */ }
  }
  await sendToTabSafe(prevTabId, { type: 'OVERLAY_HIDE' });

  liveState.state = 'idle';
  liveState.activeTabId = null;
  liveState.progress = null;
  liveState.error = null;
  liveState.lastLatencyMs = null;
  liveState.lastRtf = null;
  liveState.isSpeech = false;
  liveState.vadProb = 0;
  updateBadge('idle', prevTabId);
  await saveSessionState();
  return { ok: true };
}

async function handleGetState() {
  await restoreSessionState();
  const config = await loadConfig();
  const hasOffscreen = await hasOffscreenDocument();

  // If service worker thought it was running but offscreen died, reconcile cleanly
  if (liveState.state !== 'idle' && liveState.state !== 'error' && !hasOffscreen) {
    updateBadge('idle');
    liveState.state = 'idle';
    liveState.activeTabId = null;
    await saveSessionState();
  }

  let activeTab = null;
  try {
    const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tabs[0]) {
      activeTab = {
        id: tabs[0].id,
        title: tabs[0].title || tabs[0].url || '',
        url: tabs[0].url || '',
        restricted: isRestrictedUrl(tabs[0].url),
      };
    }
  } catch { /* ignore */ }

  // Opening the popup gives access to its tab. If that tab went to another site meanwhile, the
  // subtitles can be put on the page only now.
  if (liveState.state === 'running' && activeTab?.id === liveState.activeTabId && !activeTab.restricted) {
    chrome.tabs.sendMessage(activeTab.id, { type: 'OVERLAY_LINE' }).catch(() => showOverlay(activeTab.id).catch(() => {}));
  }

  return {
    ok: true,
    ...liveState,
    config,
    currentTab: activeTab,
    captured: await siteOf(liveState.activeTabId),
  };
}

// The site and the title of a tab as they are now, or null: Chrome tells them only for the site
// the subtitles were started on, and for those in the manifest.
async function siteOf(tabId) {
  const tab = tabId == null ? null : await chrome.tabs.get(tabId).catch(() => null);
  if (!tab?.url) return null;
  return { site: new URL(tab.url).hostname.replace(/^www\./, ''), title: tab.title || '' };
}

async function showOverlay(tabId) {
  await injectOverlayIntoTab(tabId);
  await sendToTabSafe(tabId, {
    type: 'OVERLAY_SHOW',
    state: liveState.state,
    error: forPage(liveState.error),
    config: await loadConfig(),
  });
}

chrome.tabs.onRemoved.addListener(async (tabId) => {
  await restored;
  if (liveState.activeTabId === tabId) {
    handleStopCapture().catch(() => {});
  }
});

chrome.tabs.onUpdated.addListener(async (tabId, changeInfo, tab) => {
  await restored;
  if (liveState.activeTabId !== tabId) return;
  if (changeInfo.status) updateBadge(liveState.state); // Chrome clears it for a new page
  if (changeInfo.status === 'complete' && tab?.url && !isRestrictedUrl(tab.url)) {
    // Re-inject overlay cleanly after in-tab navigation while capture stays active
    showOverlay(tabId).catch(() => {});
  }
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || typeof msg.type !== 'string') return false;
  // Never intercept messages intended directly for the offscreen document
  if (msg.type.startsWith('OFFSCREEN_')) return false;

  if (msg.type.startsWith('words-')) {
    onWords(msg, { offscreen: toOffscreen, lang: spokenLang, tab: _sender?.tab?.id, captured: liveState.activeTabId })
      .then(sendResponse)
      .catch((err) => sendResponse({ ok: false, error: err?.message || String(err) }));
    return true;
  }

  if (msg.type === 'PAGE_FULLSCREEN') {
    if (_sender?.tab) pageFullscreen(_sender.tab, msg.on);
    return false;
  }

  // Audio the page's player downloaded ahead (ahead_tap.js), and its results back to the tab.
  if (msg.type === 'AHEAD_AUDIO' || msg.type === 'AHEAD_PCM' || msg.type === 'AHEAD_RESET' || msg.type === 'AHEAD_SEEK') {
    if (_sender?.tab?.id == null || _sender.tab.id !== liveState.activeTabId) {
      sendResponse({ ok: false, error: 'not the captured tab' });
      return false;
    }
    toOffscreen({ ...msg, type: `OFFSCREEN_${msg.type}` }, false)
      .then((r) => sendResponse(r || { ok: false }))
      .catch((err) => sendResponse({ ok: false, error: err?.message || String(err) }));
    return true;
  }
  if (msg.type === 'AHEAD_UPDATE') {
    const targetTabId = msg.tabId ?? liveState.activeTabId;
    if (targetTabId != null) sendCaption(targetTabId, msg);
    return false;
  }

  // The page's subtitle cache holds or resets recognition (only the captured tab may).
  if (msg.type === 'ASR_CONTROL') {
    if (_sender?.tab?.id == null || _sender.tab.id !== liveState.activeTabId) {
      sendResponse({ ok: false, error: 'not the captured tab' });
      return false;
    }
    toOffscreen({ type: 'OFFSCREEN_ASR_CONTROL', hold: msg.hold, reset: msg.reset, flush: msg.flush }, false)
      .then((r) => sendResponse(r || { ok: false }))
      .catch((err) => sendResponse({ ok: false, error: err?.message || String(err) }));
    return true;
  }

  // Relayed fire-and-forget updates from offscreen -> captured tab
  if (msg.type === 'SUBTITLE_UPDATE') {
    liveState.lastLatencyMs = msg.latencyMs ?? liveState.lastLatencyMs;
    liveState.lastRtf = msg.rtf ?? liveState.lastRtf;
    liveState.isSpeech = Boolean(msg.isSpeech);
    liveState.vadProb = Number(msg.vadProb || 0);
    const targetTabId = msg.tabId ?? liveState.activeTabId;
    if (targetTabId != null) {
      sendCaption(targetTabId, msg);
    }
    return false;
  }

  if (msg.type === 'STATUS_UPDATE') {
    if (msg.state !== undefined) {
      liveState.state = msg.state;
      updateBadge(msg.state);
    }
    if (msg.progress !== undefined) liveState.progress = msg.progress;
    if (msg.cachedModels) liveState.cachedModels = msg.cachedModels;
    if (msg.cacheBytes !== null && msg.cacheBytes !== undefined) liveState.cacheBytes = msg.cacheBytes;
    if (msg.gpuInfo) liveState.gpuInfo = msg.gpuInfo;
    if (msg.error !== undefined) liveState.error = msg.error;
    saveSessionState().catch(() => {});

    const targetTabId = msg.tabId ?? liveState.activeTabId;
    if (targetTabId != null) {
      sendToTabSafe(targetTabId, {
        type: 'STATUS_UPDATE',
        state: liveState.state,
        progress: liveState.progress,
        error: forPage(liveState.error),
      });
    }
    return false;
  }

  // Request-response RPCs from popup / content script
  (async () => {
    switch (msg.type) {
      case 'START_CAPTURE':
        return handleStartCapture(msg);
      case 'STOP_CAPTURE':
      case 'OVERLAY_CLOSE_REQUEST':
        return handleStopCapture();
      case 'GET_STATE':
        return handleGetState();
      case 'UPDATE_CONFIG': {
        const before = await loadConfig();
        const config = await saveConfig(msg.config || {});
        if (before.lang !== config.lang && liveState.activeTabId != null) {
          sendToTabSafe(liveState.activeTabId, { type: 'words-changed' });
          if (config.lang === 'ja' && (await hasOffscreenDocument())) {
            chrome.runtime.sendMessage({ type: 'OFFSCREEN_WORDS_WARM' }).catch(() => {});
          }
        }
        if (await hasOffscreenDocument()) {
          await chrome.runtime.sendMessage({ type: 'OFFSCREEN_UPDATE_CONFIG', config }).catch(() => {});
        }
        return { ok: true, config };
      }
      case 'PREFETCH_MODEL': {
        const config = await loadConfig();
        await ensureOffscreenDocument();
        return chrome.runtime.sendMessage({
          type: 'OFFSCREEN_PREFETCH_MODEL',
          modelId: msg.modelId || DEFAULT_MODEL_ID,
          baseUrl: msg.baseUrl || config.modelBaseUrl,
        });
      }
      case 'CANCEL_DOWNLOAD':
        if (await hasOffscreenDocument()) {
          return chrome.runtime.sendMessage({ type: 'OFFSCREEN_CANCEL_DOWNLOAD' });
        }
        return { ok: true };
      case 'CLEAR_CACHE':
        await ensureOffscreenDocument();
        return chrome.runtime.sendMessage({ type: 'OFFSCREEN_CLEAR_CACHE' });
      default:
        return { ok: false, error: `Unknown message type: ${msg.type}` };
    }
  })()
    .then((res) => sendResponse(res))
    .catch((err) => sendResponse({ ok: false, error: err?.message || String(err) }));

  return true;
});

// Rehydrate session state if SW woke up after suspension
const restored = restoreSessionState();
