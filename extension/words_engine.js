// words_engine.js — Rubiyomi's word finder in the offscreen document (Japanese only).
//
// The finder is crates/rubiyomi-words compiled to WebAssembly (vendor/words/). Its
// dictionaries come in the extension's own package (dict/, made by tool/build.sh dict):
// on first use they are unpacked once into OPFS, later starts read them from there. Nothing
// is loaded until a Japanese line asks for its words.

import init, { Words, ipadicFiles, unxz, untar, jpdbParseWordsRequest, jpdbParseWordsAnswer } from './vendor/words/words_wasm.js';

const OPFS_DIR = 'rubiyomi-dict';

let wasmReady = null;
let finder = null; // Promise<Words>
let status = { state: 'idle' }; // idle | unpacking | loading | ready | error

function wasm() {
  wasmReady ??= init({ module_or_path: chrome.runtime.getURL('vendor/words/words_wasm_bg.wasm') });
  return wasmReady;
}

async function bundledVersion() {
  const res = await fetch(chrome.runtime.getURL('dict/version.json'));
  if (!res.ok) throw new Error('The dictionaries are missing from the extension: run tool/build.sh dict');
  return res.json();
}

async function bundled(name) {
  const res = await fetch(chrome.runtime.getURL(`dict/${name}`));
  if (!res.ok) throw new Error(`dict/${name} is missing from the extension`);
  return new Uint8Array(await res.arrayBuffer());
}

async function readFile(dir, name) {
  const handle = await dir.getFileHandle(name);
  return new Uint8Array(await (await handle.getFile()).arrayBuffer());
}

async function writeFile(dir, name, bytes) {
  const handle = await dir.getFileHandle(name, { create: true });
  const w = await handle.createWritable();
  await w.write(bytes);
  await w.close();
}

// The unpacked dictionaries of this version, unpacking them first when they are not there.
async function unpacked() {
  const version = await bundledVersion();
  const tag = `${version.ipadic}_${version.jmdict}`.replace(/[^\w.+-]/g, '_');
  const root = await navigator.storage.getDirectory();
  const top = await root.getDirectoryHandle(OPFS_DIR, { create: true });
  let dir = await top.getDirectoryHandle(tag, { create: true });
  const names = [...ipadicFiles(), 'jmdict.sqlite'];
  try {
    await (await dir.getFileHandle('complete')).getFile();
  } catch {
    status = { state: 'unpacking' };
    // Older versions go.
    for await (const [name] of top.entries()) if (name !== tag) await top.removeEntry(name, { recursive: true }).catch(() => {});
    const ipadic = untar(unxz(await bundled('ipadic.tar.xz')));
    for (const name of ipadicFiles()) {
      if (!ipadic[name]) throw new Error(`ipadic.tar.xz has no ${name}`);
      await writeFile(dir, name, ipadic[name]);
    }
    await writeFile(dir, 'jmdict.sqlite', unxz(await bundled('jmdict.sqlite.xz')));
    await writeFile(dir, 'complete', new TextEncoder().encode(JSON.stringify(version)));
  }
  status = { state: 'loading' };
  const files = {};
  for (const name of names) files[name] = await readFile(dir, name);
  return { files, version };
}

function load() {
  finder ??= (async () => {
    const started = performance.now();
    await wasm();
    const { files, version } = await unpacked();
    const ipadic = {};
    for (const name of ipadicFiles()) ipadic[name] = files[name];
    const w = new Words(ipadic, files['jmdict.sqlite']);
    status = { state: 'ready', version, ms: Math.round(performance.now() - started) };
    return w;
  })().catch((e) => {
    finder = null;
    status = { state: 'error', error: e.message || String(e) };
    throw e;
  });
  return finder;
}

/** The words of each text, offline: [[{ start, len, spelling, reading, meanings, pos, jmdict_id }]] in UTF-16 units. */
export async function parseOffline(texts) {
  const w = await load();
  return JSON.parse(w.words(JSON.stringify(texts)));
}

/** The word at UTF-16 offset `at` of `text`, particles included, or null. */
export async function wordAt(text, at) {
  const w = await load();
  return JSON.parse(w.wordAt(text, at));
}

/** The same, from jpdb.io's parse (one call for all texts). */
export async function parseJpdb(texts, key) {
  await wasm();
  const res = await fetch('https://jpdb.io/api/v1/parse', {
    method: 'POST',
    headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
    body: jpdbParseWordsRequest(JSON.stringify(texts)),
  });
  const body = await res.text();
  if (res.status === 401 || res.status === 403) throw new Error('jpdb.io refused the access key');
  if (res.status === 429) throw new Error('jpdb.io asked to slow down');
  if (!res.ok) throw new Error(`jpdb.io answered ${res.status}`);
  return JSON.parse(jpdbParseWordsAnswer(JSON.stringify(texts), body));
}

export function wordsStatus() {
  return status;
}

/** Unpacks and loads the dictionaries now, ahead of the first line. */
export function warmUp() {
  return load().then(() => status, () => status);
}
