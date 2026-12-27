/**
 * engine-worker.js — Dedicated ES Module Web Worker hosting:
 *   - ModelCache (OPFS / IndexedDB / CacheStorage weight management)
 *   - EngineBridge (WASM Silero VAD + incremental Mel + speaker detector + WebGPU Cohere Nano)
 *   - Direct MessagePort audio ingestion from pcm-worklet.js (zero offscreen main-thread hops!)
 *   - Zero-drop adaptive chunk coalescing + EMA adaptive chunk cadence under extreme load
 *
 * Keeping all WASM, WebGPU command encoding, mapAsync readbacks, and model I/O in this
 * dedicated Worker isolates both the video tab AND offscreen.html's AudioContext passthrough
 * from any CPU/GPU scheduling jitter.
 */

import { EngineBridge, normalizeConfig, probeWebGpu } from './engine_bridge.js';
import { DEFAULT_MODEL_ID, ModelCache } from './model_cache.js';
import { AheadStream } from './ahead.js';

const MAX_COALESCE_SAMPLES = 32000; // 2.0 s @ 16 kHz (matches WASM_PCM_STAGING_CAP — zero malloc!)
const MAX_QUEUE_SAMPLES = 48000;    // 3.0 s hard cap against GPU-hang OOM

const modelCache = new ModelCache();
const coalesceScratch = new Float32Array(MAX_COALESCE_SAMPLES);

let engine = null;
let audioPort = null;
let activeGeneration = 0;
let activeTabId = null;
let currentState = 'idle';
let currentConfig = normalizeConfig();
let lastProgress = null;
let lastError = null;
let lastGpuInfo = null;
let downloadAbortCtrl = null;

// Pending PCM buffers from AudioWorklet (zero-drop coalescing queue)
let pendingChunks = [];
let pendingSamples = 0;
let draining = false;
let drainPromise = null;

// Audio time -> wall clock. Every ingested batch leaves an anchor: the stream sample where it
// ends and the wall time (Date.now) its last chunk arrived. The page maps wall time to video
// time, so finished lines get their place in the video (the subtitle cache, subs_cache.js).
const CAPTURE_DELAY_MS = 40; // tab audio reaches the worker about this late
let pendingWall = [];
let streamSamples = 0;
let anchors = [];
let held = false;        // a cached part of the video is playing: ignore its audio
let ahead = null;        // look-ahead transcription of audio the page downloaded early (ahead.js)
// Look-ahead audio replayed by ahead_hook.js right after OVERLAY_SHOW often arrives while
// engine.init() is still loading WebGPU weights (1-3 s). Buffer it here until engine.isReady
// instead of silently dropping the first 10-20 s of the video.
const MAX_PENDING_AHEAD = 600;
let pendingAheadMsgs = [];

function aheadStream() {
  if (!ahead && engine && engine.isReady && typeof engine.fork === 'function') {
    ahead = new AheadStream({
      fork: () => engine.fork(),
      liveBusy: () => draining || pendingChunks.length > 0,
      onUpdate: (u) => postEvent({ type: 'AHEAD_UPDATE', tabId: activeTabId, ...u }),
    });
  }
  return ahead;
}

function dispatchAheadMsg(msg) {
  if (msg.type === 'AHEAD_RESET') {
    ahead?.reset();
    return;
  }
  const s = aheadStream();
  if (!s) return;
  if (msg.type === 'AHEAD_AUDIO') {
    try { s.push(msg); } catch { /* no decoder for it: stay live */ }
  } else if (msg.type === 'AHEAD_PCM') {
    try { s.pushPcm(msg.t, msg.pcm); } catch { /* ignore */ }
  } else if (msg.type === 'AHEAD_SEEK') {
    s.seek(Number(msg.t) || 0);
  }
}

function flushPendingAhead() {
  if (!pendingAheadMsgs.length || !engine || !engine.isReady) return;
  const queued = pendingAheadMsgs;
  pendingAheadMsgs = [];
  for (const m of queued) dispatchAheadMsg(m);
}

function queueOrDispatchAhead(msg) {
  if (engine && engine.isReady) {
    flushPendingAhead();
    dispatchAheadMsg(msg);
    return;
  }
  if (msg.type === 'AHEAD_RESET') {
    pendingAheadMsgs = [];
    return;
  }
  pendingAheadMsgs.push(msg);
  if (pendingAheadMsgs.length > MAX_PENDING_AHEAD) {
    pendingAheadMsgs.splice(0, pendingAheadMsgs.length - MAX_PENDING_AHEAD);
  }
}

function dropAhead({ keepPending = false } = {}) {
  if (!keepPending) pendingAheadMsgs = [];
  if (ahead) ahead.destroy().catch(() => {});
  ahead = null;
}
let controlBusy = false; // resetting the session: drop audio until done
let controlEpoch = 0;

function wallAt(sec) {
  const sample = sec * 16000;
  if (!anchors.length || !(sec > 0 || sec === 0)) return 0;
  let a = anchors[anchors.length - 1];
  for (let i = 0; i < anchors.length; i++) {
    if (anchors[i].end >= sample) { a = anchors[i]; break; }
  }
  return Math.round(a.wall - ((a.end - sample) / 16000) * 1000 - CAPTURE_DELAY_MS);
}

function timedSegments(res) {
  const segs = Array.isArray(res.finalizedSegments) ? res.finalizedSegments : [];
  return segs
    .filter((g) => g.text && g.end > g.start)
    .map((g) => ({ text: g.text, startWall: wallAt(g.start), endWall: wallAt(g.end) }));
}

// Gentle EMA adaptive chunking (only bumps 200 -> 250 ms under sustained heavy load)
let emaGpuStepMs = 0;
let highLoadStreak = 0;
let lowLoadStreak = 0;
let effectiveChunkMs = currentConfig.chunkMs;

// Diagnostics counters (for perf telemetry / tests)
let statsCoalescedSteps = 0;
let statsDroppedChunks = 0;
let statsProcessedChunks = 0;

function recycleBuffer(pcm) {
  if (audioPort && pcm instanceof Float32Array && pcm.buffer.byteLength > 0) {
    try {
      audioPort.postMessage({ type: 'RECYCLE_BUF', buffer: pcm.buffer }, [pcm.buffer]);
    } catch {
      // Port closed or buffer already detached
    }
  }
}

function clearPendingQueue() {
  while (pendingChunks.length > 0) {
    const pcm = pendingChunks.shift();
    recycleBuffer(pcm);
  }
  pendingWall = [];
  pendingSamples = 0;
}

function detachAudioPort() {
  clearPendingQueue();
  if (audioPort) {
    try {
      audioPort.onmessage = null;
      audioPort.close();
    } catch { /* ignore */ }
    audioPort = null;
  }
}

function postEvent(msg) {
  self.postMessage(msg);
}

async function emitStatus(partial = {}) {
  if (partial.state !== undefined) currentState = partial.state;
  if (partial.progress !== undefined) lastProgress = partial.progress;
  if (partial.error !== undefined) lastError = partial.error;
  if (partial.gpuInfo !== undefined) lastGpuInfo = partial.gpuInfo;

  let cachedModels = null;
  let cacheBytes = null;
  if (partial.includeCache) {
    try {
      cachedModels = await modelCache.listCachedModels();
      cacheBytes = cachedModels.reduce((s, m) => s + m.bytes, 0);
    } catch { /* ignore */ }
  }

  postEvent({
    type: 'STATUS_UPDATE',
    tabId: activeTabId,
    state: currentState,
    progress: lastProgress,
    cachedModels,
    cacheBytes,
    gpuInfo: lastGpuInfo,
    error: lastError,
    model: currentConfig.modelId,
  });
}

// Steps the chunk length up one level at a time on slower GPUs (100 -> 150 -> 200 -> 250 ms)
// and back down when there is room, so the 100 ms cadence stays smooth under load.
const CHUNK_LEVELS = [100, 150, 200, 250];

function maybeAdaptChunkMs(stepLatencyMs, skippedGpu) {
  if (skippedGpu || !audioPort) return;
  emaGpuStepMs = emaGpuStepMs === 0 ? stepLatencyMs : (0.75 * emaGpuStepMs + 0.25 * stepLatencyMs);
  const baseMs = currentConfig.chunkMs;
  const levels = CHUNK_LEVELS.filter((ms) => ms >= baseMs);
  if (!levels.length || levels[0] !== baseMs) levels.unshift(baseMs);
  const at = Math.max(0, levels.findIndex((ms) => ms >= effectiveChunkMs));
  const set = (ms) => {
    effectiveChunkMs = ms;
    try { audioPort.postMessage({ type: 'SET_CHUNK_MS', chunkMs: ms }); } catch { /* ignore */ }
  };
  if (emaGpuStepMs > 75) {
    highLoadStreak++;
    lowLoadStreak = 0;
    if (highLoadStreak >= 3 && at < levels.length - 1) {
      set(levels[at + 1]);
      highLoadStreak = 0;
    }
  } else if (emaGpuStepMs < 55) {
    lowLoadStreak++;
    highLoadStreak = 0;
    if (lowLoadStreak >= 6 && at > 0) {
      set(levels[at - 1]);
      lowLoadStreak = 0;
    }
  } else {
    highLoadStreak = 0;
    lowLoadStreak = 0;
  }
}

function scheduleDrain(gen) {
  if (draining) return;
  drainPromise = drainPending(gen).finally(() => {
    drainPromise = null;
  });
}

async function drainPending(gen) {
  if (draining) return;
  draining = true;
  try {
    while (pendingChunks.length > 0 && gen === activeGeneration) {
      if (!engine || !engine.isReady) {
        clearPendingQueue();
        break;
      }

      let inputPcm;
      let singleChunkToRecycle = null;
      let chunksInBatch = 1;

      let batchWall = pendingWall[0] || Date.now();
      if (pendingChunks.length === 1) {
        batchWall = pendingWall.shift() || batchWall;
        singleChunkToRecycle = pendingChunks.shift();
        pendingSamples = Math.max(0, pendingSamples - singleChunkToRecycle.length);
        inputPcm = singleChunkToRecycle;
      } else {
        // Zero-drop adaptive coalescing: merge queued chunks up to 2.0 s into ONE pass!
        let offset = 0;
        chunksInBatch = 0;
        while (pendingChunks.length > 0) {
          const next = pendingChunks[0];
          if (offset > 0 && offset + next.length > MAX_COALESCE_SAMPLES) break;
          pendingChunks.shift();
          batchWall = pendingWall.shift() || batchWall;
          pendingSamples = Math.max(0, pendingSamples - next.length);
          const copyLen = Math.min(next.length, MAX_COALESCE_SAMPLES - offset);
          coalesceScratch.set(copyLen === next.length ? next : next.subarray(0, copyLen), offset);
          offset += copyLen;
          chunksInBatch++;
          recycleBuffer(next);
        }
        statsCoalescedSteps++;
        inputPcm = coalesceScratch.subarray(0, offset);
      }

      const epoch = controlEpoch;
      streamSamples += inputPcm.length;
      anchors.push({ end: streamSamples, wall: batchWall });
      if (anchors.length > 3000) anchors.splice(0, anchors.length - 2000);
      try {
        const res = await engine.processChunk(inputPcm);
        statsProcessedChunks += chunksInBatch;
        if (gen !== activeGeneration) break;
        if (epoch !== controlEpoch) continue; // the session was reset under this step

        maybeAdaptChunkMs(res.latencyMs, res.skippedGpu);

        postEvent({
          type: 'SUBTITLE_UPDATE',
          tabId: activeTabId,
          committed: res.committed,
          partial: res.partial,
          isFinal: res.isFinal,
          finalized: res.finalized,
          segments: res.isFinal ? timedSegments(res) : [],
          audioWall: batchWall - CAPTURE_DELAY_MS,
          isSpeech: res.isSpeech,
          vadProb: res.vadProb,
          latencyMs: res.latencyMs,
          encMs: res.encMs,
          decMs: res.decMs,
          rtf: res.rtf,
          coalescedChunks: chunksInBatch,
          model: res.model,
        });
      } catch (err) {
        await emitStatus({
          state: 'error',
          error: `Inference error: ${err?.message || String(err)}`,
        });
      } finally {
        if (singleChunkToRecycle) {
          recycleBuffer(singleChunkToRecycle);
        }
      }
    }
  } finally {
    draining = false;
    if (pendingChunks.length > 0 && gen === activeGeneration && engine && engine.isReady) {
      scheduleDrain(gen);
    }
  }
}

function attachAudioPort(port, gen) {
  if (typeof gen === 'number' && gen > activeGeneration) {
    activeGeneration = gen;
  }
  detachAudioPort();
  audioPort = port;
  audioPort.onmessage = (ev) => {
    const msg = ev.data;
    if (!msg || msg.type !== 'PCM_CHUNK') return;
    const pcm = msg.pcm;
    if (!(pcm instanceof Float32Array) || pcm.length === 0) return;

    if (gen !== activeGeneration || !engine || !engine.isReady || held || controlBusy) {
      // Discard audio silently before engine is ready so latency starts at zero
      recycleBuffer(pcm);
      return;
    }

    // Hard safety cap only if GPU completely stalls (>3.0 s backlog)
    while (pendingSamples + pcm.length > MAX_QUEUE_SAMPLES && pendingChunks.length > 0) {
      const oldest = pendingChunks.shift();
      pendingWall.shift();
      pendingSamples = Math.max(0, pendingSamples - oldest.length);
      statsDroppedChunks++;
      recycleBuffer(oldest);
    }

    pendingChunks.push(pcm);
    pendingWall.push(Date.now());
    pendingSamples += pcm.length;
    scheduleDrain(gen);
  };
}

async function teardownEngine({ flush = false, keepPendingAhead = false } = {}) {
  dropAhead({ keepPending: keepPendingAhead });
  clearPendingQueue();
  if (drainPromise) {
    try { await drainPromise; } catch { /* ignore */ }
  }
  if (!engine) return;
  const eng = engine;
  engine = null;
  if (flush && eng.isReady) {
    try {
      const finalStep = await eng.finish();
      if (finalStep && finalStep.finalized) {
        postEvent({
          type: 'SUBTITLE_UPDATE',
          tabId: activeTabId,
          ...finalStep,
        });
      }
    } catch { /* ignore */ }
  }
  try { await eng.destroy(); } catch { /* ignore */ }
}

async function handleStartEngine({ generation, tabId, config }) {
  activeGeneration = generation;
  if (downloadAbortCtrl) {
    downloadAbortCtrl.abort();
    downloadAbortCtrl = null;
  }
  const sameTab = activeTabId === null || activeTabId === tabId;
  await teardownEngine({ flush: false, keepPendingAhead: sameTab });

  activeTabId = tabId;
  currentConfig = normalizeConfig(config);
  effectiveChunkMs = currentConfig.chunkMs;
  emaGpuStepMs = 0;
  highLoadStreak = 0;
  lowLoadStreak = 0;
  statsCoalescedSteps = 0;
  streamSamples = 0;
  anchors = [];
  held = false;
  statsDroppedChunks = 0;
  statsProcessedChunks = 0;
  lastError = null;
  lastProgress = null;

  downloadAbortCtrl = new AbortController();
  engine = new EngineBridge({
    cache: modelCache,
    config: currentConfig,
    // Silero VAD, bundled (1.2 MB): finds speech.
    vadUrl: new URL('./models/silero_vad_v5_16k.bin', import.meta.url).href,
    // Speaker-change detector, bundled (1.5 MB): splits lines where the speaker changes.
    diarUrl: new URL('./models/pyannote_seg3_q8.bin', import.meta.url).href,
    // Word timing head (bundled, 11.8 MB): lines start and end
    // within ~0.1 s of the speech. Without it, timing falls back to the VAD edges.
    ctcUrl: new URL('./models/cohere_nano_ctc_q8f.bin', import.meta.url).href,
    onStatus: (st) => {
      if (generation !== activeGeneration) return;
      emitStatus({
        state: st.state || currentState,
        progress: st.progress !== undefined ? st.progress : lastProgress,
        gpuInfo: st.gpuInfo || lastGpuInfo,
        error: st.error !== undefined ? st.error : null,
        includeCache: st.state === 'running',
      });
    },
  });

  try {
    await engine.init({ signal: downloadAbortCtrl.signal });
    if (generation !== activeGeneration) {
      await teardownEngine({ flush: false });
      return { ok: false, error: 'Cancelled during engine init' };
    }
    lastGpuInfo = engine.gpuInfo;
    flushPendingAhead();
    await emitStatus({
      state: 'running',
      error: null,
      progress: null,
      gpuInfo: engine.gpuInfo,
      includeCache: true,
    });
    return { ok: true, gpuInfo: engine.gpuInfo };
  } catch (err) {
    if (generation !== activeGeneration || err?.name === 'AbortError') {
      return { ok: false, error: 'Cancelled' };
    }
    await teardownEngine({ flush: false });
    await emitStatus({
      state: 'error',
      error: err?.message || String(err),
      gpuInfo: lastGpuInfo,
      includeCache: true,
    });
    return { ok: false, error: err?.message || String(err) };
  } finally {
    downloadAbortCtrl = null;
  }
}

async function handleStopEngine({ generation, flush = true }) {
  activeGeneration = generation;
  if (downloadAbortCtrl) {
    downloadAbortCtrl.abort();
    downloadAbortCtrl = null;
  }
  detachAudioPort();
  await teardownEngine({ flush });
  activeTabId = null;
  lastProgress = null;
  lastError = null;
  await emitStatus({ state: 'idle', error: null, progress: null, includeCache: true });
  return {
    ok: true,
    stats: {
      processedChunks: statsProcessedChunks,
      coalescedSteps: statsCoalescedSteps,
      droppedChunks: statsDroppedChunks,
    },
  };
}

// From the page's subtitle cache: hold = a cached part plays (finish the line in progress
// when asked, then ignore audio); reset = the video jumped (drop the line in progress).
async function handleControl({ hold = held, reset = false, flush = false } = {}) {
  held = Boolean(hold);
  if (!engine || !engine.isReady || (!reset && !flush && !held)) return { ok: true, held };
  controlBusy = true;
  controlEpoch++;
  try {
    clearPendingQueue();
    if (drainPromise) {
      try { await drainPromise; } catch { /* ignore */ }
    }
    if (flush && !reset) {
      try {
        const res = await engine.finish();
        if (res && res.finalized) {
          postEvent({ type: 'SUBTITLE_UPDATE', tabId: activeTabId, ...res, segments: timedSegments(res), flushed: true });
        }
      } catch { /* ignore */ }
    }
    await engine.reset();
    streamSamples = 0;
    anchors = [];
  } finally {
    controlBusy = false;
  }
  return { ok: true, held };
}

async function handleUpdateConfig({ config }) {
  currentConfig = normalizeConfig({ ...currentConfig, ...(config || {}) });
  effectiveChunkMs = currentConfig.chunkMs;
  if (audioPort && config?.chunkMs !== undefined) {
    try { audioPort.postMessage({ type: 'SET_CHUNK_MS', chunkMs: currentConfig.chunkMs }); } catch { /* ignore */ }
  }
  if (engine) {
    dropAhead(); // its session was made for the old settings
    await engine.updateConfig(currentConfig);
  }
  return { ok: true, config: currentConfig };
}

async function handlePrefetchModel({ modelId = DEFAULT_MODEL_ID, baseUrl }) {
  if (downloadAbortCtrl) {
    downloadAbortCtrl.abort();
  }
  downloadAbortCtrl = new AbortController();
  const prevState = currentState;
  lastError = null;
  await emitStatus({ state: 'downloading', error: null });
  try {
    const loaded = await modelCache.ensureModel(modelId, {
      baseUrl: baseUrl || currentConfig.modelBaseUrl,
      signal: downloadAbortCtrl.signal,
      onProgress: (progress) => {
        emitStatus({
          state: progress.phase === 'ready' ? (prevState === 'running' ? 'running' : 'idle') : 'downloading',
          progress,
          error: null,
        });
      },
    });
    await emitStatus({
      state: prevState === 'running' ? 'running' : 'idle',
      progress: null,
      error: null,
      includeCache: true,
    });
    return { ok: true, fromCache: loaded.fromCache, totalBytes: loaded.totalBytes };
  } catch (err) {
    const cancelled = err?.name === 'AbortError';
    await emitStatus({
      state: prevState === 'running' ? 'running' : 'idle',
      progress: null,
      error: cancelled ? null : (err?.message || String(err)),
      includeCache: true,
    });
    return { ok: false, cancelled, error: err?.message || String(err) };
  } finally {
    downloadAbortCtrl = null;
  }
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (!msg || typeof msg !== 'object') return;

  if (msg.type === 'ATTACH_AUDIO_PORT' && msg.port) {
    attachAudioPort(msg.port, msg.generation ?? activeGeneration);
    return;
  }

  if (msg.type === 'DETACH_AUDIO_PORT') {
    detachAudioPort();
    return;
  }

  if (
    msg.type === 'AHEAD_AUDIO' ||
    msg.type === 'AHEAD_PCM' ||
    msg.type === 'AHEAD_SEEK' ||
    msg.type === 'AHEAD_RESET'
  ) {
    queueOrDispatchAhead(msg);
    return;
  }

  if (msg.type !== 'RPC') return;
  const { id, cmd, payload } = msg;

  try {
    let result;
    switch (cmd) {
      case 'START_ENGINE':
        result = await handleStartEngine(payload || {});
        break;
      case 'STOP_ENGINE':
        result = await handleStopEngine(payload || {});
        break;
      case 'CONTROL':
        result = await handleControl(payload || {});
        break;
      case 'UPDATE_CONFIG':
        result = await handleUpdateConfig(payload || {});
        break;
      case 'PREFETCH_MODEL':
        result = await handlePrefetchModel(payload || {});
        break;
      case 'CANCEL_DOWNLOAD':
        if (downloadAbortCtrl) downloadAbortCtrl.abort();
        result = { ok: true };
        break;
      case 'CLEAR_CACHE':
        await modelCache.clearAllCache();
        await emitStatus({ includeCache: true });
        result = { ok: true };
        break;
      default:
        result = { ok: false, error: `Unknown worker command: ${cmd}` };
    }
    self.postMessage({ type: 'RPC_RESULT', id, ok: true, result });
  } catch (err) {
    self.postMessage({
      type: 'RPC_RESULT',
      id,
      ok: false,
      error: err?.message || String(err),
    });
  }
};
