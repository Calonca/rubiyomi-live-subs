/**
 * engine_bridge.js — Adapter bridging model_cache.js <-> vendor/wasm/asr_wasm.js <-> vendor/wgsl/webgpu_cohere.js.
 *
 * Scoped strictly to the single curated local ASR stack:
 *   Cohere Transcribe 2 Nano (Q4F) + Silero VAD + Speaker Detector (spk_change=1 default ON)
 *
 * Contract:
 *   16 kHz mono Float32Array chunk
 *     -> wasm_live_ingest (Silero VAD + 128-bin mel + speaker change + utterance buffer)
 *     -> WebGpuCohereEngine.encodeMel + WebGpuCohereEngine.decodeSpec (WebGPU WGSL)
 *     -> wasm_live_commit_gpu (LocalAgreement-2, https://arxiv.org/abs/2307.14743, against flicker + music filter + cleanMode)
 *     -> normalized SUBTITLE_UPDATE event
 */

import {
  DEFAULT_MODEL_BASE_URL,
  DEFAULT_MODEL_ID,
  ModelCache,
} from './model_cache.js';

export const COHERE_TOKENS = Object.freeze({
  UNKLANG: 21,
  EN: 62,
  JA: 98,
  VERBATIM: 221,
  CLEAN: 222,
});

export const DEFAULT_CONFIG = Object.freeze({
  modelId: DEFAULT_MODEL_ID,
  lang: 'ja',
  spkChange: true,
  musicFilter: true,
  punctSplit: true, // short lines on fast dialogue, and faster (one line per sentence)
  cleanMode: false,
  liveCaption: false, // plays the sound so that Chrome's Live Caption hears it once (offscreen.js)
  pauseOnWord: true, // the video stands still while a word card is open (content.js)
  chunkMs: 100,
  vadThresh: 0.35,
  vadSilenceMs: 650,
  agreeSteps: 2,
  kanjiBackoff: 1,
  stability: 50, // the popup's Subtitle updates (0 soonest, 100 fewest changes)
  modelBaseUrl: DEFAULT_MODEL_BASE_URL,
});

// The languages Cohere Transcribe 2 Nano is prompted with, by its language tokens; 'auto'
// lets the model tell.
export const LANGUAGES = Object.freeze([
  { code: 'ja', name: 'Japanese', token: 98 },
  { code: 'auto', name: 'Automatic', token: 21 },
  { code: 'en', name: 'English', token: 62 },
  { code: 'zh', name: 'Chinese', token: 50 },
  { code: 'ko', name: 'Korean', token: 110 },
  { code: 'es', name: 'Spanish', token: 169 },
  { code: 'fr', name: 'French', token: 69 },
  { code: 'de', name: 'German', token: 76 },
  { code: 'it', name: 'Italian', token: 97 },
  { code: 'pt', name: 'Portuguese', token: 149 },
  { code: 'nl', name: 'Dutch', token: 60 },
  { code: 'pl', name: 'Polish', token: 148 },
  { code: 'el', name: 'Greek', token: 77 },
  { code: 'ar', name: 'Arabic', token: 28 },
  { code: 'vi', name: 'Vietnamese', token: 194 },
]);

export function langToToken(lang) {
  const s = String(lang || 'ja').trim().toLowerCase();
  if (s === 'english') return COHERE_TOKENS.EN;
  if (s === 'unklang') return COHERE_TOKENS.UNKLANG;
  return (LANGUAGES.find((l) => l.code === s) || LANGUAGES[0]).token;
}

// Subtitle updates: five stops (left: shorter steps, fewer agreeing steps before a word is
// fixed; right: longer steps, more agreement, less flicker in live captions).
export const STABILITY_STOPS = Object.freeze([
  { at: 0, label: 'Very fast', chunkMs: 80, agreeSteps: 1, kanjiBackoff: 0 },
  { at: 25, label: 'Fast', chunkMs: 100, agreeSteps: 1, kanjiBackoff: 1 },
  { at: 50, label: 'Balanced', chunkMs: 100, agreeSteps: 2, kanjiBackoff: 1 },
  { at: 75, label: 'Steady', chunkMs: 120, agreeSteps: 2, kanjiBackoff: 2 },
  { at: 100, label: 'Very steady', chunkMs: 160, agreeSteps: 3, kanjiBackoff: 2 },
]);

export function stabilityKnobs(value) {
  const v = Math.min(100, Math.max(0, Number(value) || 0));
  const stop = STABILITY_STOPS.reduce((a, b) => (Math.abs(b.at - v) < Math.abs(a.at - v) ? b : a));
  return { stability: stop.at, chunkMs: stop.chunkMs, agreeSteps: stop.agreeSteps, kanjiBackoff: stop.kanjiBackoff };
}

export function normalizeConfig(partial = {}) {
  const chunkMs = Number(partial.chunkMs ?? DEFAULT_CONFIG.chunkMs);
  return {
    modelId: DEFAULT_MODEL_ID,
    lang: LANGUAGES.some((l) => l.code === String(partial.lang || '').toLowerCase())
      ? String(partial.lang).toLowerCase()
      : DEFAULT_CONFIG.lang,
    spkChange: partial.spkChange !== undefined ? Boolean(partial.spkChange) : DEFAULT_CONFIG.spkChange,
    musicFilter: partial.musicFilter !== undefined ? Boolean(partial.musicFilter) : DEFAULT_CONFIG.musicFilter,
    punctSplit: true, // always on: one line per sentence (no longer a setting)
    cleanMode: partial.cleanMode !== undefined ? Boolean(partial.cleanMode) : DEFAULT_CONFIG.cleanMode,
    liveCaption: Boolean(partial.liveCaption),
    pauseOnWord: partial.pauseOnWord !== undefined ? Boolean(partial.pauseOnWord) : DEFAULT_CONFIG.pauseOnWord,
    chunkMs: Number.isFinite(chunkMs) ? Math.min(250, Math.max(80, Math.round(chunkMs))) : DEFAULT_CONFIG.chunkMs,
    vadThresh: Number.isFinite(Number(partial.vadThresh)) ? Number(partial.vadThresh) : DEFAULT_CONFIG.vadThresh,
    vadSilenceMs: Number.isFinite(Number(partial.vadSilenceMs)) ? Number(partial.vadSilenceMs) : DEFAULT_CONFIG.vadSilenceMs,
    agreeSteps: Number.isFinite(Number(partial.agreeSteps)) ? Math.min(4, Math.max(1, Math.round(Number(partial.agreeSteps)))) : DEFAULT_CONFIG.agreeSteps,
    kanjiBackoff: Number.isFinite(Number(partial.kanjiBackoff)) ? Math.min(3, Math.max(0, Math.round(Number(partial.kanjiBackoff)))) : DEFAULT_CONFIG.kanjiBackoff,
    stability: Number.isFinite(Number(partial.stability)) ? Math.min(100, Math.max(0, Math.round(Number(partial.stability)))) : DEFAULT_CONFIG.stability,
    modelBaseUrl: typeof partial.modelBaseUrl === 'string' && partial.modelBaseUrl.trim()
      ? partial.modelBaseUrl.trim()
      : DEFAULT_MODEL_BASE_URL,
  };
}

/**
 * Inspect WebGPU availability, adapter info, features, and limits with actionable diagnostics.
 */
export async function probeWebGpu() {
  if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
    return {
      available: false,
      adapter: null,
      features: [],
      limits: {},
      summary: 'No WebGPU',
      diagnostics:
        'This Chrome does not offer WebGPU',
    };
  }

  let adapter = null;
  try {
    adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      adapter = await navigator.gpu.requestAdapter();
    }
  } catch (err) {
    return {
      available: false,
      adapter: null,
      features: [],
      limits: {},
      summary: 'Asking for the graphics card failed',
      diagnostics: `navigator.gpu.requestAdapter() threw: ${err?.message || String(err)}`,
    };
  }

  if (!adapter) {
    return {
      available: false,
      adapter: null,
      features: [],
      limits: {},
      summary: 'No graphics card found',
      diagnostics:
        'Chrome offers WebGPU, but no graphics card for it. The page chrome://gpu says why',
    };
  }

  let info = {};
  try {
    info = adapter.info || (typeof adapter.requestAdapterInfo === 'function' ? await adapter.requestAdapterInfo() : {});
  } catch {
    info = {};
  }

  const features = Array.from(adapter.features || []);
  const limits = {
    maxBufferSize: adapter.limits?.maxBufferSize || 0,
    maxStorageBufferBindingSize: adapter.limits?.maxStorageBufferBindingSize || 0,
    maxComputeWorkgroupStorageSize: adapter.limits?.maxComputeWorkgroupStorageSize || 0,
    maxComputeInvocationsPerWorkgroup: adapter.limits?.maxComputeInvocationsPerWorkgroup || 0,
  };

  // Newer versions of Chrome say it in `info`.
  const fallback = Boolean(info.isFallbackAdapter ?? adapter.isFallbackAdapter);
  const parts = [info.vendor, info.architecture, info.description || info.device].filter(Boolean);
  const label = parts.length > 0 ? parts.join(' · ') : 'WebGPU Adapter Ready';

  return {
    available: true,
    adapter: {
      vendor: info.vendor || '',
      architecture: info.architecture || '',
      device: info.device || '',
      description: info.description || '',
      isFallbackAdapter: fallback,
    },
    features,
    limits,
    summary: label,
    diagnostics: fallback
      ? 'Chrome runs WebGPU on the processor, not on the graphics card'
      : null,
  };
}

async function tryImportFirst(candidates) {
  const errors = [];
  for (const rel of candidates) {
    try {
      const url = new URL(rel, import.meta.url).href;
      const mod = await import(url);
      return { mod, url };
    } catch (err) {
      errors.push(`${rel}: ${err?.message || err}`);
    }
  }
  return { mod: null, url: null, errors };
}

function defaultModuleCandidates() {
  return {
    wasm: ['./vendor/wasm/asr_wasm.js'],
    cohereWgsl: ['./vendor/wgsl/webgpu_cohere.js'],
  };
}

/**
 * Wraps the Emscripten asr_wasm.js module (engine/wasm/asr_wasm_api.h) with zero-alloc
 * staging buffers.
 */
export async function resolveWasmRuntime(wasmMod) {
  let instance = wasmMod;
  if (typeof wasmMod.default === 'function') {
    instance = await wasmMod.default();
  } else if (typeof wasmMod.createAsrWasm === 'function') {
    instance = await wasmMod.createAsrWasm();
  } else if (typeof wasmMod.init === 'function') {
    const res = await wasmMod.init();
    if (res && typeof res === 'object') instance = res;
  }

  // Emscripten exports (engine/wasm/asr_wasm_api.h)
  if (
    typeof instance?._wasm_session_create === 'function' &&
    typeof instance?._wasm_live_ingest === 'function' &&
    typeof instance?._wasm_live_commit_gpu === 'function'
  ) {
    const encoder = new TextEncoder();
    const allocBytes = (u8) => {
      if (!u8 || u8.byteLength === 0) return 0;
      const ptr = instance._wasm_alloc(u8.byteLength);
      if (!ptr) throw new Error(`wasm_alloc(${u8.byteLength}) failed`);
      instance.HEAPU8.set(u8, ptr);
      return ptr;
    };
    const allocCStr = (str) => {
      if (!str) return 0;
      const u8 = encoder.encode(`${str}\0`);
      return allocBytes(u8);
    };
    const readJsonPtr = (ptr) => {
      if (!ptr) return {};
      const str = instance.UTF8ToString(ptr);
      return str ? JSON.parse(str) : {};
    };

    const optsJson = (opts) => JSON.stringify({
      lang_tok: opts.langTok ?? COHERE_TOKENS.JA,
      clean_mode: opts.cleanMode ? 1 : 0,
      spk_change: opts.spkChange ? 1 : 0,
      music_filter: opts.musicFilter ? 1 : 0,
      punct_split: opts.punctSplit ? 1 : 0,
      vad_silence_ms: opts.vadSilenceMs || 650,
      vad_thresh: opts.vadThresh ?? 0.35,
      agree_steps: opts.agreeSteps ?? 2,
      kanji_backoff: opts.kanjiBackoff ?? 1,
    });

    return {
      raw: instance,
      create(opts) {
        const vadBytes = opts?.vadBytes instanceof Uint8Array ? opts.vadBytes : null;
        const metaBytes = opts?.metaBytes instanceof Uint8Array ? opts.metaBytes : null;
        if (!metaBytes || metaBytes.byteLength === 0) {
          throw new Error('wasm_session_create requires C2WM meta.bin bytes');
        }
        const vadPtr = vadBytes ? allocBytes(vadBytes) : 0;
        const metaPtr = allocBytes(metaBytes);
        const optsPtr = allocCStr(optsJson(opts));
        let sess = 0;
        try {
          sess = instance._wasm_session_create(
            vadPtr,
            vadBytes ? vadBytes.byteLength : 0,
            metaPtr,
            metaBytes.byteLength,
            optsPtr
          );
        } finally {
          if (vadPtr) instance._wasm_free(vadPtr);
          if (metaPtr) instance._wasm_free(metaPtr);
          if (optsPtr) instance._wasm_free(optsPtr);
        }
        if (!sess) {
          throw new Error('wasm_session_create returned NULL (invalid C2WM meta.bin or SV5F vad)');
        }
        return {
          ptr: sess,
          pcmPtr: instance._wasm_session_pcm_buf(sess),
          pcmCap: instance._wasm_session_pcm_cap(sess),
          outToksPtr: instance._wasm_session_out_toks_buf(sess),
          outToksCap: instance._wasm_session_out_toks_cap(sess),
          planPtr: instance._wasm_live_get_plan(sess),
        };
      },
      setConfig(session, opts) {
        if (!session?.ptr) return;
        const jsonPtr = allocCStr(optsJson(opts));
        try {
          instance._wasm_session_set_opts_json(session.ptr, jsonPtr);
        } finally {
          instance._wasm_free(jsonPtr);
        }
      },
      ingest(session, samples) {
        let pcmPtr = session.pcmPtr;
        let tempPtr = 0;
        if (samples.length > session.pcmCap) {
          tempPtr = instance._wasm_alloc(samples.length * 4);
          pcmPtr = tempPtr;
        }
        try {
          instance.HEAPF32.set(samples, pcmPtr >> 2);
          return this._result(session, instance._wasm_live_ingest(session.ptr, pcmPtr, samples.length));
        } finally {
          if (tempPtr) instance._wasm_free(tempPtr);
        }
      },
      commitGpu(session, gpuPayload) {
        const toks = gpuPayload?.tokens || [];
        const nGen = Math.min(toks.length, session.outToksCap);
        const dst = instance.HEAP32;
        const base = session.outToksPtr >> 2;
        for (let i = 0; i < nGen; i++) {
          dst[base + i] = toks[i] | 0;
        }
        const tok0Prob = Number.isFinite(gpuPayload?.tok0Prob) ? gpuPayload.tok0Prob : -1.0;
        const tok0Ent = Number.isFinite(gpuPayload?.tok0Ent) ? gpuPayload.tok0Ent : -1.0;
        const jsonPtr = instance._wasm_live_commit_gpu(
          session.ptr,
          session.outToksPtr,
          nGen,
          tok0Prob,
          tok0Ent
        );
        return readJsonPtr(jsonPtr);
      },
      // Look-ahead: one whole piece of audio, planned in one go (action 0: no voice in it).
      piece(session, samples, startSample, cuts) {
        const cutsAt = samples.length * 4;
        const ptr = instance._wasm_alloc(cutsAt + cuts.length * 4 + 4);
        if (!ptr) throw new Error('wasm_alloc for a look-ahead piece failed');
        try {
          instance.HEAPF32.set(samples, ptr >> 2);
          instance.HEAP32.set(cuts, (ptr + cutsAt) >> 2);
          const jsonPtr = instance._wasm_ahead_piece(session.ptr, ptr, samples.length, startSample, ptr + cutsAt, cuts.length);
          return this._result(session, jsonPtr);
        } finally {
          instance._wasm_free(ptr);
        }
      },
      finish(session) {
        if (!session?.ptr) return null;
        return this._result(session, instance._wasm_live_finish(session.ptr));
      },
      // {"action":1} and {"action":2} (a last pass) ask for the GPU: the plan is read straight from
      // memory (wasm_gpu_plan_t). Any other answer is the text for the screen.
      _result(session, jsonPtr) {
        const res = readJsonPtr(jsonPtr);
        if (res.action !== 1 && res.action !== 2) return { ...res, needsGpu: false };
        const at = session.planPtr >> 2;
        const [action, melPtr, nFrames, draftPtr, nDraft, nLocked, langTok, cleanMode] = instance.HEAP32.subarray(at, at + 8);
        return {
          action,
          needsGpu: true,
          // Views into WASM memory, used up by writeBuffer before the next WASM call.
          mel: instance.HEAPF32.subarray(melPtr >>> 2, (melPtr >>> 2) + nFrames * 128),
          nFrames,
          draftToks: nDraft > 0 ? instance.HEAP32.subarray(draftPtr >>> 2, (draftPtr >>> 2) + nDraft) : null,
          nLocked,
          langTok,
          cleanMode: cleanMode !== 0,
          finalize: action === 2,
          isSpeech: true,
          vadProb: instance.HEAPF32[at + 8],
        };
      },
      loadDiar(diarBytes) {
        if (!diarBytes || !(diarBytes instanceof Uint8Array) || diarBytes.byteLength === 0) return 0;
        if (typeof instance._wasm_diar_create !== 'function') return 0;
        const ptr = allocBytes(diarBytes);
        try {
          return instance._wasm_diar_create(ptr, diarBytes.byteLength);
        } finally {
          instance._wasm_free(ptr);
        }
      },
      destroyDiar(diarHandle) {
        if (diarHandle && typeof instance._wasm_diar_destroy === 'function') {
          instance._wasm_diar_destroy(diarHandle);
        }
      },
      attachDiar(session, diarHandle) {
        if (!session?.ptr || typeof instance._wasm_session_attach_diar !== 'function') return -1;
        return instance._wasm_session_attach_diar(session.ptr, diarHandle || 0);
      },
      findSpeakerCuts(diarHandle, pcm16k, maxCuts = 256) {
        if (!diarHandle || typeof instance._wasm_diar_find_cuts !== 'function') return new Int32Array(0);
        const samples = pcm16k instanceof Float32Array ? pcm16k : new Float32Array(pcm16k);
        if (samples.length === 0) return new Int32Array(0);
        const pcmPtr = instance._wasm_alloc(samples.length * 4);
        const outPtr = instance._wasm_alloc(maxCuts * 4);
        if (!pcmPtr || !outPtr) {
          if (pcmPtr) instance._wasm_free(pcmPtr);
          if (outPtr) instance._wasm_free(outPtr);
          return new Int32Array(0);
        }
        try {
          instance.HEAPF32.set(samples, pcmPtr >> 2);
          const n = instance._wasm_diar_find_cuts(diarHandle, pcmPtr, samples.length, outPtr, maxCuts);
          if (n <= 0) return new Int32Array(0);
          return new Int32Array(instance.HEAP32.subarray(outPtr >> 2, (outPtr >> 2) + n));
        } finally {
          instance._wasm_free(pcmPtr);
          instance._wasm_free(outPtr);
        }
      },
      loadCtc(tokMapBytes, decVocabSize = 16384, blankId = 14964) {
        if (!tokMapBytes || !(tokMapBytes instanceof Uint8Array) || tokMapBytes.byteLength === 0) return 0;
        if (typeof instance._wasm_ctc_create !== 'function') return 0;
        const ptr = allocBytes(tokMapBytes);
        try {
          return instance._wasm_ctc_create(ptr, tokMapBytes.byteLength, decVocabSize | 0, blankId | 0);
        } finally {
          instance._wasm_free(ptr);
        }
      },
      destroyCtc(ctcHandle) {
        if (ctcHandle && typeof instance._wasm_ctc_destroy === 'function') {
          instance._wasm_ctc_destroy(ctcHandle);
        }
      },
      attachCtc(session, ctcHandle) {
        if (!session?.ptr || typeof instance._wasm_session_attach_ctc !== 'function') return -1;
        return instance._wasm_session_attach_ctc(session.ptr, ctcHandle || 0);
      },
      prepareCtc(session, tokens) {
        if (!session?.ptr || typeof instance._wasm_live_prepare_ctc !== 'function' || !tokens?.length) {
          return null;
        }
        const nGen = Math.min(tokens.length, session.outToksCap);
        const dst = instance.HEAP32;
        const base = session.outToksPtr >> 2;
        for (let i = 0; i < nGen; i++) dst[base + i] = tokens[i] | 0;
        const clsPtr = instance._wasm_alloc(512 * 4);
        if (!clsPtr) return null;
        try {
          const u = instance._wasm_live_prepare_ctc(session.ptr, session.outToksPtr, nGen, clsPtr, 512);
          if (u < 2) return null;
          return new Int32Array(instance.HEAP32.subarray(clsPtr >> 2, (clsPtr >> 2) + u));
        } finally {
          instance._wasm_free(clsPtr);
        }
      },
      alignCtc(session, logProbsF32, tEnc) {
        if (!session?.ptr || typeof instance._wasm_live_align_ctc !== 'function' || !logProbsF32?.length) {
          return -1;
        }
        const lpPtr = instance._wasm_alloc(logProbsF32.byteLength);
        if (!lpPtr) return -1;
        try {
          instance.HEAPF32.set(logProbsF32, lpPtr >> 2);
          return instance._wasm_live_align_ctc(session.ptr, lpPtr, tEnc | 0);
        } finally {
          instance._wasm_free(lpPtr);
        }
      },
      reset(session) {
        if (session?.ptr && typeof instance._wasm_session_reset === 'function') {
          instance._wasm_session_reset(session.ptr);
        }
      },
      destroy(session) {
        if (session?.ptr && typeof instance._wasm_session_destroy === 'function') {
          instance._wasm_session_destroy(session.ptr);
          session.ptr = 0;
        }
      },
    };
  }

  throw new Error('Loaded asr_wasm.js does not expose the engine functions');
}

async function createCohereGpuEngine(wgslMod, device, modelData, config) {
  const EngineCtor = wgslMod.WebGpuCohereEngine || wgslMod.default;
  if (!EngineCtor) {
    throw new Error('Loaded webgpu_cohere.js does not export WebGpuCohereEngine');
  }

  let engine;
  if (typeof EngineCtor.create === 'function') {
    const shards = typeof modelData.loadAllShards === 'function'
      ? await modelData.loadAllShards()
      : (modelData.shards || []);
    engine = await EngineCtor.create(device, modelData.manifest, shards, config);
  } else {
    engine = new EngineCtor(device, config);
    if (typeof engine.load === 'function') {
      await engine.load(modelData);
    } else if (typeof engine.init === 'function') {
      await engine.init(modelData);
    }
  }

  if (typeof engine.encodeMel !== 'function' || typeof engine.decodeSpec !== 'function') {
    throw new Error('WebGpuCohereEngine must expose encodeMel() and decodeSpec()');
  }
  return engine;
}

function extractFinalized(stepRes) {
  const raw = stepRes?.finalized;
  if (Array.isArray(raw)) {
    const segments = raw
      .map((item) => {
        if (typeof item === 'string') {
          const text = item.trim();
          return text ? { start: 0, end: 0, text } : null;
        }
        if (item && typeof item === 'object') {
          const text = String(item.text ?? '').trim();
          return text ? { start: Number(item.start ?? 0), end: Number(item.end ?? 0), text } : null;
        }
        return null;
      })
      .filter(Boolean);
    return {
      text: segments.map((s) => s.text).join(' '),
      segments,
    };
  }
  const text = String(raw ?? stepRes?.finalizedText ?? stepRes?.finalized_text ?? '').trim();
  return {
    text,
    segments: text ? [{ start: 0, end: 0, text }] : [],
  };
}

// 2.5 s. Before that the language is often wrong: 50 of 66 right at 1.6 s, 78 of 78 at 2.5 s.
const LANGUAGE_FRAMES = 250;

export class EngineBridge {
  constructor({
    cache = null,
    config = {},
    modulePaths = null,
    vadBytes = null,
    vadUrl = null,
    diarBytes = null,
    diarUrl = null,
    ctcBytes = null,
    ctcUrl = null,
    onStatus = null,
    onLanguage = null, // with 'auto': the code of the language heard at each step, null for one not in LANGUAGES
  } = {}) {
    this.cache = cache || new ModelCache();
    this.config = normalizeConfig(config);
    this._modulePaths = modulePaths || defaultModuleCandidates();
    this._vadBytesOpt = vadBytes instanceof Uint8Array ? vadBytes : null;
    this._vadUrlOpt = typeof vadUrl === 'string' && vadUrl ? vadUrl : null;
    this._diarBytesOpt = diarBytes instanceof Uint8Array ? diarBytes : null;
    this._diarUrlOpt = typeof diarUrl === 'string' && diarUrl ? diarUrl : null;
    this._ctcBytesOpt = ctcBytes instanceof Uint8Array ? ctcBytes : null;
    this._ctcUrlOpt = typeof ctcUrl === 'string' && ctcUrl ? ctcUrl : null;
    this._onStatus = onStatus;
    this._onLanguage = onLanguage;

    this._device = null;
    this._gpuInfo = null;
    this._wasm = null;
    this._wasmSession = null;
    this._diarHandle = 0;
    this._ctcHandle = 0;
    this._cohereEngine = null;
    this._ready = false;
    this._abortCtrl = null;
    // Shared with forks: GPU work from two sessions must not interleave.
    this._gpu = { lock: Promise.resolve() };
    this._sessionOpts = null;
    this._isFork = false;
  }

  get isReady() {
    return this._ready;
  }

  get gpuInfo() {
    return this._gpuInfo;
  }

  _emitStatus(status) {
    if (typeof this._onStatus === 'function') {
      try { this._onStatus(status); } catch { /* ignore */ }
    }
  }

  async init({ signal } = {}) {
    this._gpuInfo = await probeWebGpu();

    if (!this._gpuInfo.available) {
      const err = new Error(this._gpuInfo.diagnostics || 'WebGPU is unavailable');
      err.code = 'WEBGPU_UNAVAILABLE';
      this._emitStatus({ state: 'error', error: err.message, gpuInfo: this._gpuInfo });
      throw err;
    }

    // Step 1: Ensure the model weights are cached locally (with streaming progress)
    this._emitStatus({ state: 'downloading', gpuInfo: this._gpuInfo, model: this.config.modelId });
    const modelData = await this.cache.ensureModel(this.config.modelId, {
      baseUrl: this.config.modelBaseUrl,
      signal,
      onProgress: (progress) => {
        this._emitStatus({
          state: progress.phase === 'ready' ? 'loading' : 'downloading',
          progress,
          gpuInfo: this._gpuInfo,
          model: this.config.modelId,
        });
      },
    });

    this._emitStatus({ state: 'loading', gpuInfo: this._gpuInfo, model: this.config.modelId });

    // Step 2: Load WASM & WebGPU Cohere modules
    const [wasmRes, wgslRes] = await Promise.all([
      tryImportFirst(this._modulePaths.wasm),
      tryImportFirst(this._modulePaths.cohereWgsl),
    ]);

    if (!wasmRes.mod || !wgslRes.mod) {
      const missing = [];
      if (!wasmRes.mod) missing.push('vendor/wasm/asr_wasm.js');
      if (!wgslRes.mod) missing.push('vendor/wgsl/webgpu_cohere.js');
      const err = new Error(
        `Missing from the extension: ${missing.join(', ')}. Run tool/build.sh.`
      );
      err.code = 'ENGINE_MODULES_MISSING';
      this._emitStatus({ state: 'error', error: err.message, gpuInfo: this._gpuInfo });
      throw err;
    }

    // Step 3: Acquire WebGPU device with the features of the faster shaders
    // Falls back gracefully to Core WGSL 1.0 on any adapter without optional extensions!
    const adapter =
      (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ||
      (await navigator.gpu.requestAdapter());
    if (!adapter) {
      const err = new Error('Failed to acquire WebGPU adapter during engine startup');
      err.code = 'WEBGPU_UNAVAILABLE';
      throw err;
    }

    const wantSubgroups = adapter.features?.has('subgroups') ?? false;
    const featureTiers = [];
    // With subgroups of a fixed size the faster matrix products can run (vendor/wgsl/shaders_columns.wgsl).
    if (wantSubgroups && adapter.features.has('subgroup-size-control')) {
      featureTiers.push(['subgroups', 'subgroup-size-control']);
    }
    if (wantSubgroups) featureTiers.push(['subgroups']);
    featureTiers.push([]);

    let device = null;
    for (const feats of featureTiers) {
      try {
        device = await adapter.requestDevice(feats.length > 0 ? { requiredFeatures: feats } : undefined);
        break;
      } catch {
        // Retry with lower feature tier
      }
    }
    if (!device) {
      device = await adapter.requestDevice();
    }
    this._device = device;
    this._device.lost.then((lostInfo) => {
      this._ready = false;
      this._emitStatus({
        state: 'error',
        error: `WebGPU device lost (${lostInfo?.reason || 'unknown'}): ${lostInfo?.message || ''}`.trim(),
        gpuInfo: this._gpuInfo,
      });
    });

    // Step 4: Initialize WASM live session (VAD + Mel + LA2 + Speaker Change) & WebGPU Cohere engine
    this._wasm = await resolveWasmRuntime(wasmRes.mod);
    // Silero VAD finds the speech; captions do not work without it.
    let vadBytes = this._vadBytesOpt;
    if (!vadBytes && this._vadUrlOpt) {
      const resp = await fetch(this._vadUrlOpt, { signal }).catch(() => null);
      if (resp?.ok) vadBytes = new Uint8Array(await resp.arrayBuffer());
    }
    if (!vadBytes) {
      if (signal?.aborted) throw new DOMException('Start cancelled', 'AbortError');
      const err = new Error('Missing from the extension: models/silero_vad_v5_16k.bin. Run tool/build.sh.');
      err.code = 'ENGINE_MODULES_MISSING';
      throw err;
    }

    const sessionOpts = {
      ...this._buildWasmOpts(),
      metaBytes: modelData.metaBytes,
      vadBytes,
      manifest: modelData.manifest,
    };
    this._sessionOpts = sessionOpts;
    if (this._wasm.create) {
      this._wasmSession = await this._wasm.create(sessionOpts);
    }

    // Optional neural speaker-change diarizer (pyannote/segmentation-3.0 Q8, 1.53 MiB MIT).
    let diarBytes = this._diarBytesOpt;
    if (!diarBytes && this._diarUrlOpt) {
      try {
        const resp = await fetch(this._diarUrlOpt, { signal });
        if (resp.ok) diarBytes = new Uint8Array(await resp.arrayBuffer());
      } catch { /* without it: no split at a change of speaker */ }
    }
    if (diarBytes && this._wasm.loadDiar && this._wasm.attachDiar && this._wasmSession) {
      this._diarHandle = this._wasm.loadDiar(diarBytes);
      if (this._diarHandle) {
        this._wasm.attachDiar(this._wasmSession, this._diarHandle);
      }
    }

    this._cohereEngine = await createCohereGpuEngine(wgslRes.mod, this._device, modelData, sessionOpts);
    if (this._cohereEngine?.tier && this._gpuInfo) {
      this._gpuInfo = {
        ...this._gpuInfo,
        summary: `${this._gpuInfo.summary} (${this._cohereEngine.tier})`,
      };
    }

    // Optional native Cohere aux_ctc (80 ms CTC Viterbi alignment head, ~11.8 MiB Q8F, Apache-2.0).
    let ctcBytes = this._ctcBytesOpt;
    if (!ctcBytes && this._ctcUrlOpt) {
      try {
        const resp = await fetch(this._ctcUrlOpt, { signal });
        if (resp.ok) ctcBytes = new Uint8Array(await resp.arrayBuffer());
      } catch { /* optional fallback to VAD-trimmed timestamps */ }
    }
    if (ctcBytes) {
      this.attachCtcBytes(ctcBytes);
    }

    this._ready = true;

    this._emitStatus({
      state: 'running',
      gpuInfo: this._gpuInfo,
      model: this.config.modelId,
      fromCache: modelData.fromCache,
    });
    return { ready: true, gpuInfo: this._gpuInfo };
  }

  _buildWasmOpts() {
    const langTok = langToToken(this.config.lang);
    return {
      lang: this.config.lang,
      langTok,
      lang_tok: langTok,
      cleanMode: this.config.cleanMode,
      clean_mode: this.config.cleanMode,
      spkChange: this.config.spkChange,
      spk_change: this.config.spkChange ? 1 : -1,
      musicFilter: this.config.musicFilter,
      music_filter: this.config.musicFilter ? 1 : -1,
      punctSplit: this.config.punctSplit,
      punct_split: this.config.punctSplit ? 1 : 0,
      vadThresh: this.config.vadThresh,
      vad_thresh: this.config.vadThresh,
      vadSilenceMs: this.config.vadSilenceMs,
      vad_silence_ms: this.config.vadSilenceMs,
      agreeSteps: this.config.agreeSteps,
      agree_steps: this.config.agreeSteps,
      kanjiBackoff: this.config.kanjiBackoff,
      kanji_backoff: this.config.kanjiBackoff,
    };
  }

  async updateConfig(partial) {
    this.config = normalizeConfig({ ...this.config, ...partial });
    if (this._wasm?.setConfig) {
      const opts = this._buildWasmOpts();
      if (this._wasmSession !== null && this._wasmSession !== undefined) {
        await this._wasm.setConfig(this._wasmSession, opts);
      } else {
        await this._wasm.setConfig(opts);
      }
    }
    return this.config;
  }

  async processChunk(pcm16k) {
    if (!this._ready) {
      throw new Error('EngineBridge is not initialized');
    }
    const samples = pcm16k instanceof Float32Array ? pcm16k : new Float32Array(pcm16k);
    const t0 = performance.now();
    const audioSec = Math.max(samples.length / 16000, 0.001);

    // 1. WASM ingest: Silero VAD + Mel + Speaker Detector + utterance windowing
    const ingestRes = this._wasmSession !== null && this._wasmSession !== undefined
      ? await this._wasm.ingest(this._wasmSession, samples)
      : await this._wasm.ingest(samples);

    const needsGpu = Boolean(ingestRes?.needsGpu ?? ingestRes?.need_gpu ?? ingestRes?.runGpu);
    let stepRes = ingestRes || {};
    let encMs = 0;
    let decMs = 0;

    // 2. WebGPU Cohere Transcribe 2 Nano encode + speculative decode -> WASM LA2 commit
    let decodeTokens = 0;
    let specAccepted = 0;
    let specDrafted = 0;
    if (needsGpu) {
      const gpuStep = await this._runGpuAndCommit(ingestRes);
      stepRes = gpuStep.stepRes;
      encMs = gpuStep.encMs;
      decMs = gpuStep.decMs;
      decodeTokens = gpuStep.decodeTokens;
      specAccepted = gpuStep.specAccepted;
      specDrafted = gpuStep.specDrafted;
    }

    const latencyMs = performance.now() - t0;
    const rtf = (latencyMs / 1000) / audioSec;
    const isFinal = Boolean(stepRes?.isFinal ?? stepRes?.is_final ?? stepRes?.finalizedUtt ?? stepRes?.finalized_utt);
    const fin = extractFinalized(stepRes);
    const committed = isFinal ? '' : String(stepRes?.uttCommitted ?? stepRes?.utt_committed ?? stepRes?.committed ?? '');
    const partial = isFinal ? '' : String(stepRes?.uttPartial ?? stepRes?.utt_partial ?? stepRes?.partial ?? '');

    return {
      committed,
      partial,
      isFinal,
      finalized: fin.text,
      finalizedSegments: fin.segments,
      isSpeech: Boolean(stepRes?.isSpeech ?? stepRes?.is_speech ?? stepRes?.speechActive ?? stepRes?.speech_active ?? ingestRes?.isSpeech ?? ingestRes?.is_speech),
      vadProb: Number(stepRes?.vadProb ?? stepRes?.vad_prob ?? ingestRes?.vadProb ?? ingestRes?.vad_prob ?? 0),
      skippedGpu: !needsGpu,
      decodeTokens,
      specAccepted,
      specDrafted,
      streamSec: Number(stepRes?.stream_sec ?? ingestRes?.stream_sec ?? 0),
      latencyMs: Number(latencyMs.toFixed(1)),
      encMs: Number(encMs.toFixed(1)),
      decMs: Number(decMs.toFixed(1)),
      rtf: Number(rtf.toFixed(3)),
      model: this.config.modelId,
    };
  }

  // A second recognition session on the same model and GPU engine (its own VAD, mel and
  // utterance state). Used to transcribe audio ahead of playback next to the live session.
  async fork() {
    if (!this._ready) throw new Error('EngineBridge is not initialized');
    const side = Object.create(EngineBridge.prototype);
    Object.assign(side, {
      cache: null,
      config: this.config,
      _modulePaths: this._modulePaths,
      _onStatus: null,
      _onLanguage: this._onLanguage,
      _device: this._device,
      _gpuInfo: this._gpuInfo,
      _wasm: this._wasm,
      _cohereEngine: this._cohereEngine,
      _abortCtrl: null,
      _gpu: this._gpu,
      _sessionOpts: this._sessionOpts,
      _isFork: true,
      _wasmSession: null,
      _diarHandle: this._diarHandle, // shared weights, owned by the parent
      _ctcHandle: this._ctcHandle, // shared too (the fork's destroy() frees only its session)
      _ready: true,
    });
    if (this._wasm?.create) {
      side._wasmSession = await this._wasm.create({ ...this._sessionOpts, ...this._buildWasmOpts() });
      if (side._diarHandle && this._wasm.attachDiar && this._wasm.attachDiar(side._wasmSession, side._diarHandle) !== 0) {
        side._diarHandle = 0;
      }
      if (side._ctcHandle && this._wasm.attachCtc && this._wasm.attachCtc(side._wasmSession, side._ctcHandle) !== 0) {
        side._ctcHandle = 0;
      }
    }
    return side;
  }

  // Transcribe up to 36 s of audio as one piece, as the original model does (look-ahead only;
  // the live loop's utterance state is not touched by it on a fork). startSample places its
  // lines in the stream, cuts are the speaker changes in it (samples from its start): they and
  // pauses break its text into lines. Audio whose surest moment of voice is under minVoice (0 to 1)
  // is not transcribed. Returns { segments: [{ start, end, text }], tokens, ms, language }: the
  // language that the model hears, if `language` asks for it and the language is left open.
  async transcribePiece(pcm16k, startSample = 0, cuts = [], { minVoice = 0, language = false } = {}) {
    if (!this._ready) throw new Error('EngineBridge is not initialized');
    // Planned under the GPU lock: the plan's mel is a view into WASM memory, which another
    // session's step could move while this one waits.
    return this._withGpu(async () => {
      if (!this._ready) return { segments: [], tokens: 0, ms: 0 };
      const t0 = performance.now();
      const plan = this._wasm.piece(this._wasmSession, pcm16k, startSample, cuts);
      const planMs = performance.now() - t0;
      if (!plan?.needsGpu || plan.vadProb < minVoice) return { segments: [], tokens: 0, ms: planMs, planMs, language: null };
      const r = await this._runGpuAndCommitNow(plan, language);
      return { segments: extractFinalized(r.stepRes).segments, tokens: r.decodeTokens, ms: performance.now() - t0, planMs, language: r.language };
    });
  }

  _withGpu(fn) {
    const run = this._gpu.lock.then(fn, fn);
    this._gpu.lock = run.catch(() => {});
    return run;
  }

  async _runGpuAndCommit(plan) {
    return this._withGpu(() => this._runGpuAndCommitNow(plan));
  }

  async _runGpuAndCommitNow(plan, wantLanguage = false) {
    const mel = plan.mel || plan.melFeatures || plan.mel_features;
    const nFrames = plan.nFrames ?? plan.T_mel ?? plan.n_frames ?? (mel ? Math.floor(mel.length / 128) : 0);
    const langTok = plan.langTok ?? plan.lang_tok ?? langToToken(this.config.lang);
    const cleanMode = Boolean(plan.cleanMode ?? plan.clean_mode ?? this.config.cleanMode);
    const draftToks = plan.draftToks ?? null;
    const nLocked = plan.nLocked ?? plan.n_locked ?? 0;
    const maxNew = plan.maxNew ?? 448;

    let encMs = 0;
    let decMs = 0;
    let decOut;
    if (typeof this._cohereEngine.encodeAndDecodeSpec === 'function') {
      decOut = await this._cohereEngine.encodeAndDecodeSpec(
        mel,
        nFrames,
        langTok,
        cleanMode,
        draftToks,
        nLocked,
        maxNew
      );
      encMs = decOut?.encMs ?? 0;
      decMs = decOut?.decMs ?? 0;
    } else {
      const tEnc0 = performance.now();
      const encOut = await this._cohereEngine.encodeMel(mel, nFrames);
      encMs = performance.now() - tEnc0;

      const tDec0 = performance.now();
      decOut = await this._cohereEngine.decodeSpec(
        encOut,
        langTok,
        cleanMode,
        draftToks,
        nLocked,
        maxNew
      );
      decMs = performance.now() - tDec0;
    }

    const tokens = decOut?.tokens ?? decOut?.tokenIds ?? [];
    const specAccepted = decOut?.specAccepted ?? decOut?.spec_accepted ?? 0;
    const specDrafted = decOut?.specDrafted ?? decOut?.spec_drafted ?? (draftToks ? draftToks.length : 0);

    // Run native Cohere aux_ctc forced alignment ONLY on finalized utterances (~1.5-2.5 ms GPU + <0.5 ms WASM)
    if (
      plan.finalize &&
      tokens.length > 0 &&
      this._ctcHandle &&
      this._cohereEngine?.hasCtcHead &&
      this._wasm?.prepareCtc &&
      this._wasm?.alignCtc
    ) {
      const tEnc = Number(decOut?.T_enc ?? Math.ceil(nFrames / 8));
      const uniqueClasses = this._wasm.prepareCtc(this._wasmSession, tokens);
      if (uniqueClasses && uniqueClasses.length >= 2 && tEnc > 0) {
        const logProbs = await this._cohereEngine.computeCtcLogProbs(tEnc, uniqueClasses);
        if (logProbs) {
          this._wasm.alignCtc(this._wasmSession, logProbs, tEnc);
        }
      }
    }

    const tell = this._onLanguage && nFrames >= LANGUAGE_FRAMES;
    let language = null;
    if ((tell || wantLanguage) && tokens.length > 0 && langTok === COHERE_TOKENS.UNKLANG) {
      const token = await this._cohereEngine.detectLanguage(Number(decOut?.T_enc ?? Math.ceil(nFrames / 8)));
      language = LANGUAGES.find((l) => l.token === token)?.code ?? null;
      if (tell) this._onLanguage(language);
    }

    const gpuPayload = {
      tokens,
      text: decOut?.text ?? '',
      tok0Prob: decOut?.tok0Prob ?? decOut?.tok0_prob ?? -1.0,
      tok0Ent: decOut?.tok0Entropy ?? decOut?.tok0Ent ?? decOut?.tok0_ent ?? -1.0,
      encMs,
      decMs,
      specAccepted,
      specDrafted,
    };

    const stepRes = this._wasmSession !== null && this._wasmSession !== undefined
      ? await this._wasm.commitGpu(this._wasmSession, gpuPayload)
      : await this._wasm.commitGpu(gpuPayload);
    return {
      stepRes,
      encMs,
      decMs,
      decodeTokens: tokens.length,
      specAccepted,
      specDrafted,
      language,
    };
  }

  async finish() {
    if (!this._ready) return null;
    if (this._wasm?.finish) {
      let res = this._wasmSession !== null && this._wasmSession !== undefined
        ? await this._wasm.finish(this._wasmSession)
        : await this._wasm.finish();
      let encMs = 0;
      let decMs = 0;
      let decodeTokens = 0;
      if (res && (res.needsGpu || res.action === 2) && this._cohereEngine) {
        const gpuStep = await this._runGpuAndCommit(res);
        res = gpuStep.stepRes;
        encMs = gpuStep.encMs;
        decMs = gpuStep.decMs;
        decodeTokens = gpuStep.decodeTokens;
      }
      const fin = extractFinalized(res);
      if (fin.text) {
        return {
          committed: '',
          partial: '',
          isFinal: true,
          finalized: fin.text,
          finalizedSegments: fin.segments,
          isSpeech: false,
          vadProb: 0,
          decodeTokens,
          encMs: Number(encMs.toFixed(1)),
          decMs: Number(decMs.toFixed(1)),
          latencyMs: Number((encMs + decMs).toFixed(1)),
          rtf: 0,
          model: this.config.modelId,
        };
      }
    }
    return null;
  }

  get hasNeuralDiar() {
    return Boolean(this._diarHandle);
  }

  get hasCtcAlign() {
    return Boolean(this._ctcHandle && this._cohereEngine?.hasCtcHead);
  }

  /**
   * Attach native Cohere aux_ctc ("C2CT" v1) weights to WebGPU + tok_map to WASM.
   * Returns true if attached successfully.
   */
  attachCtcBytes(c2ctBytes) {
    if (!this._cohereEngine?.loadCtcHead || !this._wasm?.loadCtc || !this._wasm?.attachCtc || !this._wasmSession) {
      return false;
    }
    try {
      const info = this._cohereEngine.loadCtcHead(c2ctBytes);
      const prev = this._ctcHandle;
      const next = this._wasm.loadCtc(info.tokMapBytes, info.decVocabSize, info.blankId);
      if (!next) return false;
      const rc = this._wasm.attachCtc(this._wasmSession, next);
      if (rc !== 0) {
        this._wasm.destroyCtc?.(next);
        return false;
      }
      this._ctcHandle = next;
      if (prev) this._wasm.destroyCtc?.(prev);
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Standalone speaker-cut finder on arbitrary 16 kHz mono PCM. Returns Int32Array of cut sample offsets.
   */
  findSpeakerCuts(pcm16k, maxCuts = 256) {
    if (!this._ready || !this._diarHandle) return new Int32Array(0);
    if (!this._wasm?.findSpeakerCuts) return new Int32Array(0);
    return this._wasm.findSpeakerCuts(this._diarHandle, pcm16k, maxCuts);
  }

  async reset() {
    if (this._wasm?.reset) {
      if (this._wasmSession !== null && this._wasmSession !== undefined) {
        await this._wasm.reset(this._wasmSession);
      } else {
        await this._wasm.reset();
      }
    }
  }

  async destroy() {
    this._ready = false;
    if (this._isFork) {
      // Only its own session: the model, GPU engine and device belong to the parent.
      try {
        if (this._wasm?.destroy && this._wasmSession != null) await this._wasm.destroy(this._wasmSession);
      } catch { /* ignore */ }
      this._wasmSession = null;
      this._wasm = null;
      this._cohereEngine = null;
      this._device = null;
      return;
    }
    if (this._abortCtrl) {
      this._abortCtrl.abort();
      this._abortCtrl = null;
    }
    try {
      if (this._cohereEngine?.destroy) await this._cohereEngine.destroy();
    } catch { /* ignore */ }
    this._cohereEngine = null;

    try {
      if (this._wasm?.destroy) {
        if (this._wasmSession !== null && this._wasmSession !== undefined) {
          await this._wasm.destroy(this._wasmSession);
        } else {
          await this._wasm.destroy();
        }
      }
      if (this._diarHandle && this._wasm?.destroyDiar) {
        this._wasm.destroyDiar(this._diarHandle);
      }
      if (this._ctcHandle && this._wasm?.destroyCtc) {
        this._wasm.destroyCtc(this._ctcHandle);
      }
    } catch { /* ignore */ }
    this._diarHandle = 0;
    this._ctcHandle = 0;
    this._wasmSession = null;
    this._wasm = null;

    try {
      if (this._device?.destroy) this._device.destroy();
    } catch { /* ignore */ }
    this._device = null;
  }
}
