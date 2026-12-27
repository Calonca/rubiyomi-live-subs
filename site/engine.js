// The page's side of the extension's own engine. The engine runs in speech_worker.js, on this computer.
import { probeWebGpu } from './engine/engine_bridge.js';
import { explain } from './engine/problems.js';

const RATE = 16000; // what the engine hears
const MAX_FILE_S = 30 * 60; // the whole sound is decoded into memory
const MAX_FILE_BYTES = 500e6;
const BAR_MS = 64; // one bar of the moving wave

/** Something the page has words for: see is the name of a panel in try.js, or there are title and text. */
export class Problem extends Error {
  constructor(what) {
    super(what.see || what.title);
    Object.assign(this, what);
  }
}

function problemOf(message) {
  if (/^HTTP 4/.test(message)) return new Problem({ title: 'The speech file was not found', text: 'Try again later.' });
  const said = explain(message);
  return new Problem(said.gpu ? { see: 'gpu' } : said);
}

/* ------------------------------ The worker ------------------------------ */

let worker = null;
let nextId = 1;
const calls = new Map();
let events = {}; // of the microphone or file at work: line, lines, progress, problem

function startWorker() {
  // A worker loaded from an address follows only the policy sent with that file, and GitHub Pages sends
  // none. One made from a blob follows the page's Content-Security-Policy.
  const code = `import ${JSON.stringify(new URL('speech_worker.js', import.meta.url).href)};`;
  worker = new Worker(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })), { type: 'module' });
  worker.onmessage = ({ data }) => {
    if (data.event) {
      events[data.event]?.(data.event === 'problem' ? problemOf(data.message) : data);
      return;
    }
    const call = calls.get(data.id);
    calls.delete(data.id);
    if (data.error === undefined) call.resolve(data.result);
    else call.reject(problemOf(data.error));
  };
  worker.onerror = (e) => {
    worker = null;
    for (const call of calls.values()) call.reject(problemOf(e.message || 'the engine did not start'));
    calls.clear();
  };
}

function call(cmd, args = {}, transfer = []) {
  if (!worker) startWorker();
  return new Promise((resolve, reject) => {
    calls.set(nextId, { resolve, reject });
    worker.postMessage({ id: nextId++, cmd, ...args }, transfer);
  });
}

async function checkGpu() {
  const gpu = await probeWebGpu();
  if (!gpu.available || gpu.adapter.isFallbackAdapter) throw new Problem({ see: 'gpu' });
}

const starting = (on) => on.wait('Starting the speech model', 'This takes a few seconds.');

/** Gets the model ready. on.progress is called only if it has to be downloaded. */
async function loadModel(lang, on, signal) {
  events = on;
  signal.addEventListener('abort', () => worker?.postMessage({ cmd: 'cancel' }), { once: true });
  starting(on);
  await call('load', { lang });
  signal.throwIfAborted();
}

/** Lines stay a moment after the last word, unless the next one comes. */
const placed = (lines) => {
  const sorted = lines.filter((l) => l.text).sort((x, y) => x.a - y.a);
  return sorted.map((l, i) => ({ ...l, b: Math.min(l.b + 1, sorted[i + 1]?.a ?? Infinity) }));
};

/* ------------------------------ The microphone ------------------------------ */

async function openMicrophone(on) {
  const { state } = await navigator.permissions.query({ name: 'microphone' }).catch(() => ({}));
  if (state !== 'granted') on.wait('Allow the microphone', 'Your browser asks for it now. The sound stays on your computer.');
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    throw new Problem({ see: e.name === 'NotAllowedError' ? 'mic' : 'nomic' });
  }
}

const closeMicrophone = (mic) => mic.getTracks().forEach((t) => t.stop());

/**
 * Asks for the microphone, gets the model ready and listens until signal is aborted. No sound is kept.
 * on: wait(title, text), progress({ done, all, speed }), started(), level(0..1), line({ text, done, lang, heardFrom }),
 * ended() when the microphone goes away, problem(Problem).
 */
export async function listen(lang, on, signal) {
  starting(on);
  await checkGpu();
  signal.throwIfAborted();
  let mic = await openMicrophone(on);
  signal.addEventListener('abort', () => closeMicrophone(mic), { once: true });
  try {
    signal.throwIfAborted();
    // Not kept open during a download.
    const progress = (p) => {
      closeMicrophone(mic);
      on.progress(p);
    };
    await loadModel(lang, { ...on, progress }, signal);
    if (mic.getAudioTracks()[0].readyState === 'ended') mic = await openMicrophone(on);
    signal.throwIfAborted();
  } catch (e) {
    closeMicrophone(mic);
    throw e;
  }

  const ctx = new AudioContext();
  signal.addEventListener('abort', () => ctx.close(), { once: true });
  await ctx.audioWorklet.addModule(new URL('engine/pcm-worklet.js', import.meta.url));
  const channel = new MessageChannel();
  const ear = new AudioWorkletNode(ctx, 'pcm-resampler-processor', { processorOptions: { targetSampleRate: RATE, chunkMs: 100 } });
  ear.port.postMessage({ type: 'SET_OUTPUT_PORT', port: channel.port1 }, [channel.port1]);
  await call('listen', { port: channel.port2 }, [channel.port2]);
  signal.throwIfAborted();
  mic.getAudioTracks()[0].onended = () => on.ended();
  const source = ctx.createMediaStreamSource(mic);
  source.connect(ear).connect(ctx.destination); // it writes silence
  const meter = ctx.createAnalyser();
  source.connect(meter);
  on.started();
  const wave = new Float32Array(meter.fftSize);
  const timer = setInterval(() => {
    meter.getFloatTimeDomainData(wave);
    on.level(Math.min(1, Math.sqrt(Math.sqrt(wave.reduce((sum, v) => sum + v * v, 0) / wave.length)) * 1.4));
  }, BAR_MS);
  signal.addEventListener('abort', () => clearInterval(timer), { once: true });
}

/** Another language while listening: used at once, also for the line being spoken. */
export const changeLanguage = (lang) => call('language', { lang });

/* ------------------------------ A file ------------------------------ */

function probe(url) {
  return new Promise((resolve, reject) => {
    const v = document.createElement('video');
    v.preload = 'metadata';
    v.muted = true;
    v.onloadedmetadata = () => {
      resolve({ duration: v.duration, video: v.videoWidth > 0 });
      v.removeAttribute('src');
      v.load();
    };
    v.onerror = reject;
    v.src = url;
  });
}

async function decode(file) {
  const sound = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await file.arrayBuffer());
  const pcm = sound.getChannelData(0);
  const more = sound.numberOfChannels;
  for (let c = 1; c < more; c++) {
    const other = sound.getChannelData(c);
    for (let i = 0; i < pcm.length; i++) pcm[i] += other[i];
  }
  if (more > 1) for (let i = 0; i < pcm.length; i++) pcm[i] /= more;
  return pcm;
}

function peaksOf(pcm, n = 400) {
  const k = Math.max(1, pcm.length / n);
  const peaks = Array.from({ length: n }, (_, i) => {
    let max = 0;
    for (let j = Math.floor(i * k); j < (i + 1) * k && j < pcm.length; j += 4) max = Math.max(max, Math.abs(pcm[j]));
    return max;
  });
  const top = Math.max(...peaks) || 1;
  return peaks.map((p) => p / top);
}

/**
 * Opens a file and starts to write its subtitles with the extension's look-ahead. Gives
 * { name, file, url, video, duration, peaks, lines: [{ a, b, text, lang }] } before the lines are there:
 * on.lines(result) follows each time there are more. result.heard is how far they go, in seconds, result.finished that this was the last time.
 */
export async function openFile(file, lang, on, signal) {
  if (file.size > MAX_FILE_BYTES) throw new Problem({ see: 'long' });
  const url = URL.createObjectURL(file);
  signal.addEventListener('abort', () => URL.revokeObjectURL(url), { once: true });
  const unreadable = () => {
    throw new Problem({ see: 'file' });
  };
  const { duration, video } = await probe(url).catch(unreadable);
  const tooLong = (s) => {
    if (s > MAX_FILE_S) throw new Problem({ see: 'long' });
  };
  if (isFinite(duration)) tooLong(duration); // some WebM files do not say how long they are
  await checkGpu();
  signal.throwIfAborted();
  const pcm = await decode(file).catch(unreadable);
  signal.throwIfAborted();
  const seconds = pcm.length / RATE;
  tooLong(seconds);
  const result = { name: file.name, file, url, video, duration: isFinite(duration) ? duration : seconds, peaks: peaksOf(pcm), lines: [], heard: 0 };
  await loadModel(lang, on, signal);
  events = {
    ...on,
    lines({ lines, heard, finished }) {
      Object.assign(result, { lines: placed(lines), heard, finished });
      on.lines(result);
    },
  };
  await call('file', { pcm }, [pcm.buffer]);
  return result;
}
