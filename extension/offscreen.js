/**
 * offscreen.js — Lightweight MV3 Offscreen Document hosting:
 *   1. Tab audio capture (getUserMedia with chromeMediaSource:'tab')
 *   2. The captured sound played on, as capturing mutes the tab (playOn)
 *   3. 16 kHz AudioWorklet resampler (pcm-worklet.js) wired via direct MessageChannel
 *      directly into the dedicated WebGPU + WASM Worker (engine-worker.js)
 *   4. Thin RPC bridge between background/popup and engine-worker.js
 *
 * ZERO WASM, WebGPU, or model I/O executes on offscreen.html's main thread.
 */

import './japanese.js';
import { normalizeConfig } from './engine_bridge.js';
import { DEFAULT_MODEL_ID } from './model_cache.js';
import { whenIdle } from './offscreen_page.js';

// Rubiyomi's word finder, loaded only when a Japanese line asks for its words.
const wordsEngine = () => import('./words_engine.js');

// Japanese lines leave here with their words (offline, ~1-2 ms), so the page draws them in
// colour from the first frame. Only once the dictionaries are loaded: before that the lines go
// as they are and the page asks for their words itself. In order: one chain for all.
let isJapanese = globalThis.__rubiyomiJapanese.judge(); // a new one for every start
let wordsMod = null;
let wordsWarming = false;
let relayChain = Promise.resolve();

function shownTexts(msg) {
  const texts = [];
  if (msg.type === 'AHEAD_UPDATE') {
    for (const l of msg.lines || []) texts.push(String(l.text || ''));
  } else if (msg.isFinal) {
    texts.push(String(msg.finalized || '').trim());
    for (const g of msg.segments || []) texts.push(String(g.text || ''));
  } else {
    texts.push(`${msg.committed || ''}${msg.partial || ''}`);
  }
  return [...new Set(texts.filter((t) => t && isJapanese(t, currentConfig.lang)))];
}

async function withWords(msg) {
  const texts = shownTexts(msg);
  if (!texts.length) return msg;
  if (wordsMod?.wordsStatus().state !== 'ready') {
    if (!wordsWarming) {
      wordsWarming = true;
      wordsEngine().then((m) => { wordsMod = m; return m.warmUp(); }).finally(() => { wordsWarming = false; });
    }
    return msg;
  }
  try {
    const results = await wordsMod.parseOffline(texts);
    const words = {};
    texts.forEach((t, i) => { words[t] = results[i] || []; });
    return { ...msg, words };
  } catch {
    return msg;
  }
}

function relayLine(msg) {
  relayChain = relayChain.then(() => withWords(msg)).then(sendRuntime, () => sendRuntime(msg));
}

let audioCtx = null;
let mediaStream = null;
let player = null;
let sourceNode = null;
let workletNode = null;
let silentGain = null;

let activeTabId = null;
let currentState = 'idle';
let currentConfig = normalizeConfig();
let lastProgress = null;
let lastError = null;
let lastGpuInfo = null;
let stopGeneration = 0;

// Persistent dedicated ES Module Worker for WASM + WebGPU + ModelCache
let engineWorker = null;
let nextRpcId = 1;
const pendingRpcs = new Map();

function sendRuntime(msg) {
  try {
    const p = chrome.runtime.sendMessage(msg);
    if (p && typeof p.catch === 'function') p.catch(() => {});
  } catch {
    // Extension context reloading or no receiver open
  }
}

function emitStatusLocal(partial = {}) {
  if (partial.state !== undefined) currentState = partial.state;
  if (partial.progress !== undefined) lastProgress = partial.progress;
  if (partial.error !== undefined) lastError = partial.error;
  if (partial.gpuInfo !== undefined) lastGpuInfo = partial.gpuInfo;

  sendRuntime({
    type: 'STATUS_UPDATE',
    tabId: activeTabId,
    state: currentState,
    progress: lastProgress,
    cachedModels: partial.cachedModels ?? null,
    cacheBytes: partial.cacheBytes ?? null,
    gpuInfo: lastGpuInfo,
    error: lastError,
    model: currentConfig.modelId,
  });
}

function ensureWorker() {
  if (engineWorker) return engineWorker;
  const workerUrl = chrome.runtime.getURL('engine-worker.js');
  const w = new Worker(workerUrl, { type: 'module', name: 'cohere-asr-engine' });

  w.onmessage = (ev) => {
    const msg = ev.data;
    if (!msg || typeof msg !== 'object') return;

    if (msg.type === 'RPC_RESULT') {
      const entry = pendingRpcs.get(msg.id);
      if (entry) {
        pendingRpcs.delete(msg.id);
        if (msg.ok) entry.resolve(msg.result);
        else entry.reject(new Error(msg.error || 'Worker RPC failed'));
      }
      return;
    }

    if (msg.type === 'STATUS_UPDATE') {
      if (msg.state !== undefined) currentState = msg.state;
      if (msg.progress !== undefined) lastProgress = msg.progress;
      if (msg.error !== undefined) lastError = msg.error;
      if (msg.gpuInfo !== undefined) lastGpuInfo = msg.gpuInfo;
      sendRuntime(msg);
      return;
    }

    if (msg.type === 'SUBTITLE_UPDATE' || msg.type === 'AHEAD_UPDATE') {
      relayLine(msg);
    }
  };

  w.onerror = (err) => {
    const message = err?.message || 'Engine worker crashed unexpectedly';
    for (const entry of pendingRpcs.values()) {
      entry.reject(new Error(message));
    }
    pendingRpcs.clear();
    engineWorker = null;
    emitStatusLocal({ state: 'error', error: message });
  };

  engineWorker = w;
  return w;
}

function workerRpc(cmd, payload = {}, transfer = []) {
  const w = ensureWorker();
  const id = nextRpcId++;
  return new Promise((resolve, reject) => {
    pendingRpcs.set(id, { resolve, reject });
    w.postMessage({ type: 'RPC', id, cmd, payload }, transfer);
  });
}

async function teardownAudio() {
  if (engineWorker) {
    try { engineWorker.postMessage({ type: 'DETACH_AUDIO_PORT' }); } catch { /* ignore */ }
  }
  if (workletNode) {
    try {
      workletNode.port.postMessage({ type: 'STOP' });
      workletNode.port.onmessage = null;
      workletNode.disconnect();
    } catch { /* ignore */ }
    workletNode = null;
  }
  if (sourceNode) {
    try { sourceNode.disconnect(); } catch { /* ignore */ }
    sourceNode = null;
  }
  if (silentGain) {
    try { silentGain.disconnect(); } catch { /* ignore */ }
    silentGain = null;
  }
  if (player) {
    player.srcObject = null;
    player = null;
  }
  if (mediaStream) {
    for (const track of mediaStream.getTracks()) {
      try { track.stop(); } catch { /* ignore */ }
    }
    mediaStream = null;
  }
  if (audioCtx) {
    try { await audioCtx.close(); } catch { /* ignore */ }
    audioCtx = null;
  }
}

// The captured sound goes to the speakers, or nobody hears the tab. Through the AudioContext, the
// quickest way. But Chrome's Live Caption listens to every AudioContext: it hears the speech twice,
// from the tab and from here, and its one window jumps between the two texts. It does not listen to
// an element that plays a MediaStream, which is about 75 ms later: only if the user wants it.
async function playOn() {
  const node = sourceNode;
  if (!node) return;
  const speakers = audioCtx.destination;
  if (!currentConfig.liveCaption) {
    node.connect(speakers);
    if (player) player.srcObject = null;
    player = null;
    return;
  }
  if (player) return;
  const element = new Audio();
  element.srcObject = mediaStream;
  try {
    await element.play();
  } catch {
    if (node === sourceNode) node.connect(speakers);
    return;
  }
  if (node !== sourceNode || player || !currentConfig.liveCaption) {
    element.srcObject = null;
    return;
  }
  player = element;
  try { node.disconnect(speakers); } catch { /* was not connected */ }
}

async function startCapture({ tabId, streamId, config }) {
  const gen = ++stopGeneration;
  await teardownAudio();

  activeTabId = tabId;
  currentConfig = normalizeConfig(config);
  isJapanese = globalThis.__rubiyomiJapanese.judge();
  lastError = null;
  lastProgress = null;

  emitStatusLocal({ state: 'starting', error: null, progress: null });

  // 1. Capture the tab's sound and play it on at once: from here on the tab itself is silent.
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        mandatory: {
          chromeMediaSource: 'tab',
          chromeMediaSourceId: streamId,
        },
      },
      video: false,
    });
  } catch (err) {
    emitStatusLocal({
      state: 'error',
      error: `Tab audio capture failed: ${err?.message || String(err)}`,
    });
    return { ok: false, error: lastError };
  }

  if (gen !== stopGeneration) {
    await teardownAudio();
    return { ok: false, error: 'Cancelled during capture startup' };
  }

  // Stop gracefully if the tab audio track ends externally (e.g. tab navigated/closed)
  const audioTracks = mediaStream.getAudioTracks();
  if (audioTracks[0]) {
    audioTracks[0].addEventListener('ended', () => {
      if (gen === stopGeneration && currentState !== 'idle') {
        track(stopCapture).catch(() => {});
      }
    });
  }

  const worker = ensureWorker();

  try {
    audioCtx = new AudioContext();
    if (audioCtx.state === 'suspended') {
      await audioCtx.resume();
    }

    sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    await playOn();

    const workletUrl = chrome.runtime.getURL('pcm-worklet.js');
    await audioCtx.audioWorklet.addModule(workletUrl);

    workletNode = new AudioWorkletNode(audioCtx, 'pcm-resampler-processor', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: {
        targetSampleRate: 16000,
        chunkMs: currentConfig.chunkMs,
      },
    });

    // Direct AudioWorklet <-> Engine Worker MessageChannel (zero offscreen main-thread hops!)
    const channel = new MessageChannel();
    workletNode.port.postMessage({ type: 'SET_OUTPUT_PORT', port: channel.port1 }, [channel.port1]);
    worker.postMessage({ type: 'ATTACH_AUDIO_PORT', generation: gen, port: channel.port2 }, [channel.port2]);

    // Silent sink guarantees Chrome continuously pumps AudioWorkletProcessor.process()
    silentGain = audioCtx.createGain();
    silentGain.gain.value = 0;

    sourceNode.connect(workletNode);
    workletNode.connect(silentGain);
    silentGain.connect(audioCtx.destination);
  } catch (err) {
    await teardownAudio();
    emitStatusLocal({
      state: 'error',
      error: `Audio pipeline setup failed: ${err?.message || String(err)}`,
    });
    return { ok: false, error: lastError };
  }

  // 2. Initialize WebGPU + WASM engine inside the dedicated Worker
  try {
    const res = await workerRpc('START_ENGINE', {
      generation: gen,
      tabId,
      config: currentConfig,
    });
    if (gen !== stopGeneration) {
      return { ok: false, error: 'Cancelled during engine init' };
    }
    if (!res?.ok) {
      await teardownAudio();
      return { ok: false, error: res?.error || lastError || 'Engine init failed' };
    }
    if (res.gpuInfo) lastGpuInfo = res.gpuInfo;
    return res;
  } catch (err) {
    if (gen !== stopGeneration) {
      return { ok: false, error: 'Cancelled' };
    }
    await teardownAudio();
    emitStatusLocal({
      state: 'error',
      error: err?.message || String(err),
    });
    return { ok: false, error: lastError };
  }
}

async function stopCapture() {
  const gen = ++stopGeneration;
  await teardownAudio();
  activeTabId = null;
  lastProgress = null;
  lastError = null;
  if (engineWorker) {
    try {
      await workerRpc('STOP_ENGINE', { generation: gen, flush: true });
      return { ok: true };
    } catch { /* ignore */ }
  }
  emitStatusLocal({ state: 'idle', error: null, progress: null });
  return { ok: true };
}

async function updateConfig(partial) {
  currentConfig = normalizeConfig({ ...currentConfig, ...partial });
  if (workletNode && partial?.chunkMs !== undefined) {
    workletNode.port.postMessage({ type: 'SET_CHUNK_MS', chunkMs: currentConfig.chunkMs });
  }
  if (partial?.liveCaption !== undefined) await playOn();
  if (engineWorker) {
    await workerRpc('UPDATE_CONFIG', { config: currentConfig });
  }
  return { ok: true, config: currentConfig };
}

// Without work for a minute the page is closed (offscreen_page.js), and its memory is free again.
const track = whenIdle({ busy: () => mediaStream !== null, tell: () => sendRuntime({ type: 'PAGE_IDLE' }) });

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || typeof msg.type !== 'string' || !msg.type.startsWith('OFFSCREEN_')) {
    return false;
  }

  track(async () => {
    switch (msg.type) {
      case 'OFFSCREEN_START':
        return startCapture(msg);
      case 'OFFSCREEN_STOP':
        return stopCapture();
      case 'OFFSCREEN_UPDATE_CONFIG':
        return updateConfig(msg.config || {});
      case 'OFFSCREEN_PREFETCH_MODEL':
        return workerRpc('PREFETCH_MODEL', {
          modelId: msg.modelId || DEFAULT_MODEL_ID,
          baseUrl: msg.baseUrl || currentConfig.modelBaseUrl,
        });
      case 'OFFSCREEN_CANCEL_DOWNLOAD':
        return workerRpc('CANCEL_DOWNLOAD');
      case 'OFFSCREEN_AHEAD_AUDIO':
      case 'OFFSCREEN_AHEAD_PCM':
      case 'OFFSCREEN_AHEAD_SEEK':
      case 'OFFSCREEN_AHEAD_RESET': {
        if (!engineWorker && activeTabId === null) return { ok: false };
        const w = engineWorker || ensureWorker();
        w.postMessage({ ...msg, type: msg.type.slice('OFFSCREEN_'.length) });
        return { ok: true };
      }
      case 'OFFSCREEN_ASR_CONTROL':
        return engineWorker ? workerRpc('CONTROL', { hold: msg.hold, reset: msg.reset, flush: msg.flush }) : { ok: false };
      case 'OFFSCREEN_CLEAR_CACHE':
        return workerRpc('CLEAR_CACHE');
      case 'OFFSCREEN_WORDS_PARSE': {
        const engine = await wordsEngine();
        const results = msg.mode === 'jpdb' ? await engine.parseJpdb(msg.texts, msg.key) : await engine.parseOffline(msg.texts);
        return { ok: true, results };
      }
      case 'OFFSCREEN_WORD_AT':
        return { ok: true, word: await (await wordsEngine()).wordAt(msg.text, msg.at) };
      case 'OFFSCREEN_WORDS_WARM':
        wordsMod = await wordsEngine();
        return { ok: true, status: await wordsMod.warmUp() };
      case 'OFFSCREEN_WORDS_STATUS':
        return { ok: true, status: (await wordsEngine()).wordsStatus() };
      default:
        return { ok: false, error: `Unknown offscreen message: ${msg.type}` };
    }
  })
    .then((res) => sendResponse(res))
    .catch((err) => sendResponse({ ok: false, error: err?.message || String(err) }));

  return true;
});
