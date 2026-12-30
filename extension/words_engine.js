// words_engine.js — the word finder in the offscreen document (Japanese only).
//
// word-parser of rubiyomi-core, compiled into vendor/words/. Its dictionary comes in the extension's own
// package (dict/, made by tool/build.sh dict): on first use it is unpacked once into OPFS, later
// starts read it from there. Nothing is loaded until a Japanese line asks for its words.

import { version } from './dict_store.js';

let running = null; // Promise of the worker with the dictionary
let status = { state: 'idle' }; // idle | unpacking | loading | ready | error

function startWorker() {
  const worker = new Worker(chrome.runtime.getURL('words_worker.js'), { type: 'module' });
  const waiting = new Map();
  let last = 0;
  const fail = (message) => {
    for (const { reject } of waiting.values()) reject(new Error(message));
    waiting.clear();
  };
  worker.onmessage = ({ data }) => {
    const w = waiting.get(data.id);
    waiting.delete(data.id);
    if (data.error !== undefined) w?.reject(new Error(data.error));
    else w?.resolve(data.result);
  };
  worker.onerror = (e) => fail(e.message || 'The word finder stopped');
  return {
    ask: (op, args) => new Promise((resolve, reject) => {
      waiting.set(++last, { resolve, reject });
      worker.postMessage({ id: last, op, args });
    }),
    end() {
      worker.terminate();
      fail('The word finder was ended');
    },
  };
}

async function open() {
  const started = performance.now();
  status = { state: 'loading' };
  let worker = startWorker();
  try {
    if (!(await worker.ask('has'))) {
      status = { state: 'unpacking' };
      await worker.ask('unpack');
      // Unpacking takes much memory; the finder starts without it.
      worker.end();
      worker = startWorker();
      status = { state: 'loading' };
    }
    await worker.ask('load');
    status = { state: 'ready', version: await version(), ms: Math.round(performance.now() - started) };
  } catch (e) {
    worker.end();
    running = null;
    status = { state: 'error', error: e.message || String(e) };
    throw e;
  }
  return worker;
}

const load = () => (running ??= open());

/** The words of each text: [[{ start, len, spelling, reading, meanings, pos, jmdict_id, inflection }]] in UTF-16 units. */
export async function parse(texts) {
  return (await load()).ask('words', { texts });
}

export function wordsStatus() {
  return status;
}

/** Unpacks and loads the dictionary now, ahead of the first line. */
export function warmUp() {
  return load().then(() => status, () => status);
}

/** How many bytes of memory the finder's WebAssembly has, 0 before it runs. */
export async function finderMemory() {
  return running ? (await running).ask('memory') : 0;
}
