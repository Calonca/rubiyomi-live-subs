// Runs the extension's engine (engine/, put there by tool/make_site.py) for engine.js: the live session for
// the microphone, and the look-ahead for a file.
import { AheadStream } from './engine/ahead.js';
import { EngineBridge } from './engine/engine_bridge.js';
import { ModelCache } from './engine/model_cache.js';

const RATE = 16000;
const MAX_STEP = 2 * RATE; // sound that waited is given to the engine at most 2 s at a time
const MAX_WAITING = 3 * RATE; // a computer that is too slow leaves out the oldest
const FEED = 5 * RATE;
const FEED_AHEAD_S = 60; // of a file, how much waits in the look-ahead

const cache = new ModelCache();
const small = (file) => new URL(`./engine/models/${file}`, import.meta.url).href;
const post = (event, data) => self.postMessage({ event, ...data });

let engine = null;
let loading = Promise.resolve();
let download = null; // to cancel it
let live = null; // the microphone at work: { lang, stop() }
let ahead = null; // the file at work
let detected = null; // the language the model heard in the last step, if it was left open

const heardLanguage = () => (engine.config.lang === 'auto' ? detected : engine.config.lang);

const problem = (e) => {
  stopFile();
  post('problem', { message: e.message || String(e) });
};

async function load(lang, { signal }) {
  signal.throwIfAborted();
  if (engine?.isReady) {
    await engine.updateConfig({ lang });
    return;
  }
  await engine?.destroy();
  engine = null;
  const next = new EngineBridge({
    cache,
    config: { lang },
    vadUrl: small('silero_vad_v5_16k.bin'),
    diarUrl: small('pyannote_seg3_q8.bin'),
    ctcUrl: small('cohere_nano_ctc_q8f.bin'),
    onLanguage: (code) => (detected = code),
    onStatus: ({ state, progress, error }) => {
      if (state === 'downloading' && /^(downloading|verifying)$/.test(progress?.phase)) {
        post('progress', { done: progress.bytesLoaded / 1e6, all: progress.bytesTotal / 1e6, speed: progress.mbPerSec * 1.048576 });
      } else if (state === 'error' && next === engine && (live || ahead)) problem(new Error(error)); // the graphics card went away
    },
  });
  try {
    await next.init({ signal });
  } catch (e) {
    await next.destroy();
    throw e;
  }
  engine = next;
}

/* ------------------------------ The microphone: live, as it is spoken ------------------------------ */

/**
 * Gives for each piece of sound the time at which its end was heard, on the clock of the page. The pieces
 * follow each other exactly, and the one of the last 5 s that waited least for this worker sets the clock.
 */
function soundClock() {
  const late = [];
  let heard = 0; // ms of sound
  return (samples) => {
    heard += (samples / RATE) * 1000;
    late.push(performance.timeOrigin + performance.now() - heard);
    if (late.length > 50) late.shift();
    return Math.min(...late) + heard;
  };
}

async function listen(port) {
  await live?.stop();
  await engine.reset();
  detected = null;
  const waiting = [];
  let samples = 0; // in waiting
  const clock = soundClock();
  let heardAt = 0; // the end of the newest sound in waiting
  let shown = '';
  let busy = null;

  const work = async () => {
    while (waiting.length) {
      let n = 0;
      let count = 0;
      while (count < waiting.length && (!count || n + waiting[count].length <= MAX_STEP)) n += waiting[count++].length;
      const pcm = new Float32Array(n);
      let at = 0;
      for (const part of waiting.splice(0, count)) {
        pcm.set(part, at);
        at += part.length;
      }
      samples -= n;
      const from = heardAt - ((samples + n) / RATE) * 1000; // where the sound of this step starts
      if (me.lang) {
        await engine.updateConfig({ lang: me.lang });
        me.lang = null;
      }
      const r = await engine.processChunk(pcm);
      const text = r.isFinal ? r.finalized : `${r.committed}${r.partial}`;
      if (r.isFinal || text !== shown) post('line', { text, done: r.isFinal, lang: heardLanguage(), heardFrom: from });
      shown = r.isFinal ? '' : text;
    }
  };
  port.onmessage = ({ data }) => {
    if (data.type !== 'PCM_CHUNK') return;
    heardAt = clock(data.pcm.length);
    waiting.push(data.pcm);
    samples += data.pcm.length;
    while (samples > MAX_WAITING) samples -= waiting.shift().length;
    busy ??= work()
      .catch(problem)
      .finally(() => (busy = null));
  };
  const me = {
    lang: null, // chosen meanwhile: used from the next step on, also for the line being spoken
    async stop() {
      port.onmessage = null;
      port.close();
      waiting.length = 0;
      while (busy) await busy;
      if (live === me) live = null;
    },
  };
  live = me;
}

/* ------------------------------ A file: the look-ahead ------------------------------ */

// A failure ends it. Left alone, it would try the same sound again and again.
class FileAhead extends AheadStream {
  _fail(where, e) {
    if (this === ahead) problem(e);
  }
}

function stopFile() {
  const old = ahead;
  ahead = null;
  old?.destroy();
}

function base64(pcm) {
  const bytes = new Uint8Array(Int16Array.from(pcm, (v) => Math.max(-1, Math.min(1, v)) * 32767).buffer);
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

function transcribe(pcm) {
  stopFile();
  detected = null;
  const seconds = pcm.length / RATE;
  const pieces = new Map(); // the latest lines of every piece, with the language heard in it
  let fed = 0;
  const feed = (heard) => {
    while (fed < pcm.length && fed / RATE < heard + FEED_AHEAD_S) {
      stream.pushPcm(fed / RATE, base64(pcm.subarray(fed, fed + FEED)));
      fed += FEED;
      // Sound from much later ends the last piece at once.
      if (fed >= pcm.length) stream.pushPcm(seconds + 60, '');
    }
  };
  const stream = new FileAhead({
    fork: () => engine.fork(),
    liveBusy: () => false,
    onUpdate: ({ piece, lines, heardTo, draft }) => {
      const lang = heardLanguage();
      pieces.set(
        piece,
        lines.map((l) => ({ a: l.s, b: l.e, text: l.text, lang: l.lang || lang })),
      );
      const finished = !draft && heardTo > seconds - 0.01;
      post('lines', {
        lines: [...pieces.values()].flat(),
        heard: Math.min(heardTo, seconds),
        finished,
      });
      if (finished) stopFile();
      else feed(heardTo);
    },
  });
  ahead = stream;
  feed(0);
}

/* ------------------------------ Messages ------------------------------ */

const COMMANDS = {
  load({ lang }) {
    stopFile();
    const mine = (download = new AbortController());
    loading = loading.catch(() => {}).then(() => load(lang, mine));
    return loading;
  },
  cancel() {
    download?.abort();
    stopFile();
    live?.stop();
  },
  listen: ({ port }) => listen(port),
  language({ lang }) {
    if (live) live.lang = lang;
  },
  file: ({ pcm }) => transcribe(pcm),
};

self.onmessage = async ({ data }) => {
  try {
    const result = await COMMANDS[data.cmd](data);
    if (data.id) self.postMessage({ id: data.id, result });
  } catch (e) {
    if (data.id) self.postMessage({ id: data.id, error: e.message || String(e) });
  }
};
