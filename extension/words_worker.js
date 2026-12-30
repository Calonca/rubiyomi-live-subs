// words_worker.js — the word finder (word-parser of rubiyomi-core) in a worker of its own: WebAssembly never
// gives memory back by itself, only when its worker ends. words_engine.js starts it.
//
// Asked with { id, op, args }, answers { id, result } or { id, error }.

import init, { Words, unxz } from './vendor/words/words_wasm.js';
import { folder, forgetOld } from './dict_store.js';

const PACK = 'words.pack';

async function writeFile(dir, name, bytes) {
  const handle = await dir.getFileHandle(name, { create: true });
  const w = await handle.createWritable();
  await w.write(bytes);
  await w.close();
}

let words = null;

const OPS = {
  /** Whether the dictionary of this version is unpacked. */
  async has() {
    await forgetOld();
    return (await folder()).getFileHandle('complete').then(() => true, () => false);
  },

  async unpack() {
    const res = await fetch(new URL(`dict/${PACK}.xz`, import.meta.url));
    if (!res.ok) throw new Error(`dict/${PACK}.xz is missing from the extension: run tool/build.sh dict`);
    const dir = await folder();
    await writeFile(dir, PACK, unxz(new Uint8Array(await res.arrayBuffer())));
    await writeFile(dir, 'complete', new Uint8Array());
  },

  async load() {
    const handle = await (await folder()).getFileHandle(PACK);
    words = new Words(new Uint8Array(await (await handle.getFile()).arrayBuffer()));
  },

  words: ({ texts }) => JSON.parse(words.words(JSON.stringify(texts))),
  memory: async () => (await ready).memory.buffer.byteLength,
};

const ready = init({ module_or_path: new URL('vendor/words/words_wasm_bg.wasm', import.meta.url) });

self.onmessage = async ({ data: { id, op, args } }) => {
  try {
    await ready;
    self.postMessage({ id, result: await OPS[op](args || {}) });
  } catch (e) {
    self.postMessage({ id, error: e?.message || String(e) });
  }
};
