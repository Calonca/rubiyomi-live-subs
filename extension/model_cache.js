/**
 * model_cache.js — downloads the speech model once and keeps it (OPFS, or the Cache API).
 *
 * Cohere Transcribe 2 Nano (4-bit, Apache-2.0) comes as one GGUF (280 MB of it); gguf.js makes
 * the engine's files (250 MB) from it as it arrives, and only those are stored. The small models
 * (finding speech, changes of speaker, word timing) are inside the extension, in models/.
 *
 * Features:
 *   - Primary storage in Origin Private File System (OPFS) with automatic Cache API fallback
 *   - asr-web-v1 manifests (engine/pack/web_format.md); the speech model's is model.json
 *   - 2-way parallel shard downloading with streaming byte-level progress & MB/s speed
 *   - SHA-256 verification via crypto.subtle.digest before committing shards
 *   - Clean resume on retry (already-verified shards are preserved and skipped)
 *   - Local folder import via FileSystemDirectoryHandle or FileList (<input webkitdirectory>)
 */

import { GgufModel } from './gguf.js';

export const DEFAULT_MODEL_ID = 'cohere-nano-q4f';

// The model's page. Only this line decides where the model comes from;
// README.md links to the page.
export const DEFAULT_MODEL_BASE_URL =
  'https://huggingface.co/Calonca/cohere-transcribe-2.0-nano-gguf/resolve/main';
export const LOCAL_DEV_BASE_URL = 'http://127.0.0.1:8765';

export const MODELS = Object.freeze({
  'cohere-nano-q4f': Object.freeze({
    id: 'cohere-nano-q4f',
    name: 'Cohere Transcribe 2 Nano (Q4F)',
    shortName: 'Cohere Nano WebGPU',
    family: 'cohere',
    arch: 'cohere-nano',
    quant: 'q4f-mixed',
    approxBytes: 292763168,
    approxLabel: '~280 MB',
    license: 'Apache-2.0',
    subdir: 'cohere-nano-q4f',
    shared: false,
    description: 'Mixed Q4F/Q8F WebGPU model with speaker-change & music filtering',
  }),
});

const READY_MARKER = '.ready.json';
const MANIFEST_FILE = 'manifest.json';
const CACHE_ORIGIN = 'https://asr-cache.local/v1';

export function sanitizeRelFile(name) {
  if (typeof name !== 'string' || !name.trim()) {
    throw new Error(`Invalid manifest filename: ${String(name)}`);
  }
  const clean = name.trim();
  if (clean.includes('..') || clean.includes('/') || clean.includes('\\') || clean.startsWith('.')) {
    throw new Error(`Unsafe manifest filename rejected: ${clean}`);
  }
  return clean;
}

function bytesToHex(u8) {
  let out = '';
  for (let i = 0; i < u8.length; i++) {
    out += u8[i].toString(16).padStart(2, '0');
  }
  return out;
}

/* Pure-JS SHA-256 fallback used only if crypto.subtle is unavailable (non-secure contexts). */
const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

function sha256Fallback(data) {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  const bitLen = bytes.length * 8;
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const buf = new Uint8Array(paddedLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false);
  dv.setUint32(paddedLen - 4, bitLen >>> 0, false);

  let h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
  let h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;
  const w = new Uint32Array(64);
  const ror = (x, n) => (x >>> n) | (x << (32 - n));

  for (let off = 0; off < paddedLen; off += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
  }
  const out = new Uint8Array(32);
  const odv = new DataView(out.buffer);
  [h0, h1, h2, h3, h4, h5, h6, h7].forEach((v, i) => odv.setUint32(i * 4, v, false));
  return bytesToHex(out);
}

export async function sha256Hex(input) {
  const u8 = input instanceof Uint8Array
    ? input
    : input instanceof ArrayBuffer
      ? new Uint8Array(input)
      : ArrayBuffer.isView(input)
        ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
        : new TextEncoder().encode(String(input));
  if (globalThis.crypto?.subtle?.digest) {
    const view = (u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength)
      ? u8.buffer
      : u8.slice().buffer;
    const digest = await globalThis.crypto.subtle.digest('SHA-256', view);
    return bytesToHex(new Uint8Array(digest));
  }
  return sha256Fallback(u8);
}

const SUPPORTED_MANIFEST_FORMATS = new Set(['asr-web-v1']);

/**
 * Parse an asr-web-v1 manifest into a normalized list of artifacts.
 * Supports:
 *   - meta: { file, bytes, sha256 } (e.g. C2WM meta.bin)
 *   - shards: [{ file, bytes, sha256 }, ...] (e.g. shard_00.bin .. shard_04.bin)
 *   - files: [{ file, bytes, sha256 }, ...]
 */
export function parseManifestFiles(manifest) {
  if (!manifest || typeof manifest !== 'object') {
    throw new Error('Invalid manifest.json: expected JSON object');
  }
  if (manifest.format && !SUPPORTED_MANIFEST_FORMATS.has(manifest.format)) {
    throw new Error(
      `Unsupported manifest format "${manifest.format}" (expected "asr-web-v1")`
    );
  }
  const entries = [];
  const seen = new Set();

  const pushEntry = (raw, kind, shardIndex = -1) => {
    if (!raw) return;
    const obj = typeof raw === 'string' ? { file: raw } : raw;
    const file = sanitizeRelFile(obj.file || obj.name || obj.path);
    if (seen.has(file)) return;
    seen.add(file);
    entries.push({
      file,
      bytes: Number.isFinite(obj.bytes) ? obj.bytes : (Number.isFinite(obj.size) ? obj.size : 0),
      download: obj.download, // bytes to download for it, if not the same as its size
      sha256: typeof obj.sha256 === 'string' && obj.sha256.trim() ? obj.sha256.trim().toLowerCase() : null,
      kind,
      shardIndex,
    });
  };

  if (manifest.meta) {
    pushEntry(manifest.meta, 'meta', -1);
  }
  if (Array.isArray(manifest.shards)) {
    manifest.shards.forEach((s, idx) => pushEntry(s, 'shard', idx));
  }
  if (Array.isArray(manifest.files)) {
    manifest.files.forEach((f, idx) => pushEntry(f, 'file', idx));
  }

  if (entries.length === 0) {
    throw new Error('manifest.json contains no meta, shards or files');
  }
  return entries;
}

function normalizeBaseUrl(url) {
  const raw = (url || DEFAULT_MODEL_BASE_URL).trim();
  return raw.replace(/\/+$/, '');
}

function cacheUrlFor(modelId, filename) {
  return `${CACHE_ORIGIN}/${encodeURIComponent(modelId)}/${encodeURIComponent(filename)}`;
}

async function fetchBufferWithProgress(url, { signal, onChunk } = {}) {
  const resp = await fetch(url, { signal, cache: 'no-store' });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  const contentLength = Number(resp.headers.get('content-length') || 0);
  if (!resp.body || typeof resp.body.getReader !== 'function') {
    const ab = await resp.arrayBuffer();
    const u8 = new Uint8Array(ab);
    if (onChunk) onChunk(u8.byteLength);
    return u8;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      chunks.push(value);
      received += value.byteLength;
      if (onChunk) onChunk(value.byteLength, contentLength);
    }
  }

  const out = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

export class ModelCache {
  constructor({ backend = 'auto', rootDir = 'asr-models-v1', cacheName = 'asr-models-v1' } = {}) {
    this._preferredBackend = backend;
    this._rootDirName = rootDir;
    this._cacheName = cacheName;
    this._backend = null;
    this._opfsRoot = null;
    this._cacheObj = null;
    this._initPromise = null;
  }

  get backend() {
    return this._backend || this._preferredBackend;
  }

  async init() {
    if (this._backend) return this._backend;
    if (this._initPromise) return this._initPromise;

    this._initPromise = (async () => {
      const tryOpfs = this._preferredBackend === 'auto' || this._preferredBackend === 'opfs';
      if (tryOpfs && typeof navigator !== 'undefined' && navigator.storage?.getDirectory) {
        try {
          const root = await navigator.storage.getDirectory();
          const appDir = await root.getDirectoryHandle(this._rootDirName, { create: true });
          // Verify write support (some locked-down / incognito contexts disallow createWritable)
          const probe = await appDir.getFileHandle('.probe', { create: true });
          if (typeof probe.createWritable === 'function') {
            const w = await probe.createWritable();
            await w.write(new Uint8Array([1]));
            await w.close();
            await appDir.removeEntry('.probe').catch(() => {});
            this._opfsRoot = appDir;
            this._backend = 'opfs';
            return 'opfs';
          }
          await appDir.removeEntry('.probe').catch(() => {});
        } catch {
          if (this._preferredBackend === 'opfs') {
            throw new Error('OPFS storage requested but unavailable in this browser context');
          }
        }
      }

      if (typeof caches !== 'undefined' && typeof caches.open === 'function') {
        this._cacheObj = await caches.open(this._cacheName);
        this._backend = 'cache';
        return 'cache';
      }

      throw new Error('Neither OPFS nor Cache API is available in this browser context');
    })();

    try {
      return await this._initPromise;
    } catch (err) {
      this._initPromise = null;
      throw err;
    }
  }

  /* ---------------------- Low-level Storage Primitives ---------------------- */

  async _opfsModelDir(modelId, create = false) {
    await this.init();
    return this._opfsRoot.getDirectoryHandle(modelId, { create });
  }

  async _readFile(modelId, filename) {
    await this.init();
    if (this._backend === 'opfs') {
      try {
        const dir = await this._opfsModelDir(modelId, false);
        const fh = await dir.getFileHandle(filename, { create: false });
        const file = await fh.getFile();
        return new Uint8Array(await file.arrayBuffer());
      } catch {
        return null;
      }
    }
    const resp = await this._cacheObj.match(cacheUrlFor(modelId, filename));
    if (!resp) return null;
    return new Uint8Array(await resp.arrayBuffer());
  }

  async _readJson(modelId, filename) {
    const bytes = await this._readFile(modelId, filename);
    if (!bytes) return null;
    try {
      return JSON.parse(new TextDecoder().decode(bytes));
    } catch {
      return null;
    }
  }

  async _writeFile(modelId, filename, bytes) {
    await this.init();
    const u8 = bytes instanceof Uint8Array
      ? bytes
      : bytes instanceof ArrayBuffer
        ? new Uint8Array(bytes)
        : new TextEncoder().encode(String(bytes));

    if (this._backend === 'opfs') {
      const dir = await this._opfsModelDir(modelId, true);
      const fh = await dir.getFileHandle(filename, { create: true });
      const writable = await fh.createWritable();
      try {
        await writable.write(u8);
        await writable.close();
      } catch (err) {
        await writable.abort().catch(() => {});
        throw err;
      }
      return;
    }

    const resp = new Response(u8, {
      headers: {
        'Content-Type': filename.endsWith('.json') ? 'application/json' : 'application/octet-stream',
        'X-ASR-Bytes': String(u8.byteLength),
      },
    });
    await this._cacheObj.put(cacheUrlFor(modelId, filename), resp);
  }

  async _writeJson(modelId, filename, obj) {
    await this._writeFile(modelId, filename, JSON.stringify(obj, null, 2));
  }

  async _getFileMeta(modelId, filename) {
    await this.init();
    if (this._backend === 'opfs') {
      try {
        const dir = await this._opfsModelDir(modelId, false);
        const fh = await dir.getFileHandle(filename, { create: false });
        const file = await fh.getFile();
        return { exists: true, size: file.size };
      } catch {
        return { exists: false, size: 0 };
      }
    }
    const resp = await this._cacheObj.match(cacheUrlFor(modelId, filename));
    if (!resp) return { exists: false, size: 0 };
    const hdr = Number(resp.headers.get('X-ASR-Bytes'));
    if (Number.isFinite(hdr) && hdr >= 0) {
      return { exists: true, size: hdr };
    }
    const ab = await resp.arrayBuffer();
    return { exists: true, size: ab.byteLength };
  }

  async _listModelFiles(modelId) {
    await this.init();
    const files = [];
    if (this._backend === 'opfs') {
      let dir;
      try {
        dir = await this._opfsModelDir(modelId, false);
      } catch {
        return files;
      }
      for await (const [name, handle] of dir.entries()) {
        if (handle.kind === 'file') {
          const f = await handle.getFile();
          files.push({ name, size: f.size });
        }
      }
      return files;
    }

    const prefix = `${CACHE_ORIGIN}/${encodeURIComponent(modelId)}/`;
    const keys = await this._cacheObj.keys();
    for (const req of keys) {
      if (!req.url.startsWith(prefix)) continue;
      const name = decodeURIComponent(req.url.slice(prefix.length));
      const meta = await this._getFileMeta(modelId, name);
      files.push({ name, size: meta.size });
    }
    return files;
  }

  async deleteCachedModel(modelId) {
    await this.init();
    if (this._backend === 'opfs') {
      try {
        await this._opfsRoot.removeEntry(modelId, { recursive: true });
      } catch {
        // Not present
      }
      return;
    }
    const prefix = `${CACHE_ORIGIN}/${encodeURIComponent(modelId)}/`;
    const keys = await this._cacheObj.keys();
    await Promise.all(
      keys.filter((r) => r.url.startsWith(prefix)).map((r) => this._cacheObj.delete(r))
    );
  }

  async clearAllCache() {
    await this.init();
    for (const id of Object.keys(MODELS)) {
      await this.deleteCachedModel(id);
    }
    if (this._backend === 'opfs') {
      const names = [];
      for await (const [name] of this._opfsRoot.entries()) names.push(name);
      for (const n of names) {
        await this._opfsRoot.removeEntry(n, { recursive: true }).catch(() => {});
      }
    } else {
      const keys = await this._cacheObj.keys();
      await Promise.all(keys.map((r) => this._cacheObj.delete(r)));
    }
  }

  /* ------------------------ Cache Status & Inspection ------------------------ */

  async getModelStatus(modelId) {
    await this.init();
    const spec = MODELS[modelId] || {
      id: modelId,
      name: modelId,
      shortName: modelId,
      approxBytes: 0,
      approxLabel: '',
      license: 'Apache-2.0',
      subdir: modelId,
    };
    const files = await this._listModelFiles(modelId);
    const dataFiles = files.filter((f) => !f.name.startsWith('.'));
    const bytes = dataFiles.reduce((s, f) => s + f.size, 0);
    const readyInfo = await this._readJson(modelId, READY_MARKER);
    const manifest = await this._readJson(modelId, MANIFEST_FILE);

    let ready = false;
    let shardCount = 0;
    let cachedShards = 0;
    let expectedBytes = spec.approxBytes || 0;

    if (manifest) {
      try {
        const entries = parseManifestFiles(manifest);
        const shardEntries = entries.filter((e) => e.kind === 'shard' || e.kind === 'file');
        shardCount = shardEntries.length;
        expectedBytes = entries.reduce((s, e) => s + (e.bytes || 0), 0) || expectedBytes;
        const sizeMap = new Map(files.map((f) => [f.name, f.size]));
        let allPresent = true;
        for (const e of entries) {
          const sz = sizeMap.get(e.file);
          const ok = sz !== undefined && (e.bytes <= 0 || sz === e.bytes);
          if (ok && (e.kind === 'shard' || e.kind === 'file')) cachedShards++;
          if (!ok) allPresent = false;
        }
        ready = Boolean(readyInfo && allPresent);
      } catch {
        ready = false;
      }
    }

    return {
      id: modelId,
      name: spec.name,
      shortName: spec.shortName,
      approxLabel: spec.approxLabel,
      license: spec.license,
      shared: Boolean(spec.shared),
      ready,
      partial: !ready && bytes > 0,
      bytes,
      expectedBytes,
      shardCount,
      cachedShards,
      updatedAt: readyInfo?.updatedAt || null,
      source: readyInfo?.source || null,
      backend: this._backend,
    };
  }

  async listCachedModels() {
    await this.init();
    const out = [];
    for (const id of Object.keys(MODELS)) {
      out.push(await this.getModelStatus(id));
    }
    return out;
  }

  async getCacheSizeBytes() {
    const list = await this.listCachedModels();
    return list.reduce((sum, item) => sum + item.bytes, 0);
  }

  /* ---------------------- Loading Cached Model Weights ---------------------- */

  async loadCachedModel(modelId, { verifyHashes = false } = {}) {
    await this.init();
    const manifest = await this._readJson(modelId, MANIFEST_FILE);
    const readyInfo = await this._readJson(modelId, READY_MARKER);
    if (!manifest || !readyInfo) {
      throw new Error(`Model "${modelId}" is not cached locally`);
    }
    const entries = parseManifestFiles(manifest);
    const metaEntry = entries.find((e) => e.kind === 'meta') || null;
    const shardEntries = entries.filter((e) => e.kind === 'shard' || e.kind === 'file');

    let metaBytes = null;
    let meta = null;
    if (metaEntry) {
      metaBytes = await this._readFile(modelId, metaEntry.file);
      if (!metaBytes) {
        throw new Error(`Cached meta file missing for ${modelId}: ${metaEntry.file}`);
      }
      if (verifyHashes && metaEntry.sha256) {
        const digest = await sha256Hex(metaBytes);
        if (digest !== metaEntry.sha256) {
          throw new Error(`Cached meta SHA-256 mismatch for ${metaEntry.file}`);
        }
      }
      if (metaEntry.file.endsWith('.json')) {
        meta = JSON.parse(new TextDecoder().decode(metaBytes));
      } else {
        // Binary metadata blob (e.g. C2WM v1 meta.bin)
        meta = typeof manifest.meta === 'object' ? { ...manifest.meta } : { file: metaEntry.file };
      }
    }

    const totalBytes = entries.reduce((s, e) => s + (e.bytes || 0), 0);

    const getFile = async (filename) => {
      const clean = sanitizeRelFile(filename);
      const data = await this._readFile(modelId, clean);
      if (!data) throw new Error(`Cached file missing for ${modelId}: ${clean}`);
      return data;
    };

    const getShard = async (index) => {
      const entry = shardEntries[index];
      if (!entry) throw new RangeError(`Shard index ${index} out of range (0..${shardEntries.length - 1})`);
      const data = await this._readFile(modelId, entry.file);
      if (!data) throw new Error(`Cached shard missing for ${modelId}: ${entry.file}`);
      if (verifyHashes && entry.sha256) {
        const digest = await sha256Hex(data);
        if (digest !== entry.sha256) {
          throw new Error(`Cached shard SHA-256 mismatch for ${entry.file}`);
        }
      }
      return data;
    };

    const loadAllShards = async () => {
      const out = [];
      for (let i = 0; i < shardEntries.length; i++) {
        out.push(await getShard(i));
      }
      return out;
    };

    return {
      modelId,
      manifest,
      meta,
      metaBytes,
      shardsMeta: shardEntries,
      shardCount: shardEntries.length,
      totalBytes,
      backend: this._backend,
      fromCache: true,
      getFile,
      getShard,
      loadAllShards,
    };
  }

  /* --------------------- Downloading & SHA-256 Verifying --------------------- */

  async _verifyCachedEntry(modelId, entry) {
    const info = await this._getFileMeta(modelId, entry.file);
    if (!info.exists) return false;
    if (entry.bytes > 0 && info.size !== entry.bytes) return false;
    if (entry.sha256) {
      const bytes = await this._readFile(modelId, entry.file);
      if (!bytes) return false;
      const digest = await sha256Hex(bytes);
      return digest === entry.sha256;
    }
    return true;
  }

  async _fetchManifest() {
    return (await fetch(new URL('./model.json', import.meta.url))).json();
  }

  async ensureModel(
    modelId = DEFAULT_MODEL_ID,
    {
      baseUrl = DEFAULT_MODEL_BASE_URL,
      signal = undefined,
      onProgress = null,
      concurrency = 2,
      forceRefresh = false,
    } = {}
  ) {
    await this.init();

    // Fast path: already verified and cached locally -> zero network traffic!
    if (!forceRefresh) {
      const status = await this.getModelStatus(modelId);
      if (status.ready) {
        const loaded = await this.loadCachedModel(modelId);
        if (onProgress) {
          onProgress({
            modelId,
            phase: 'ready',
            fromCache: true,
            bytesLoaded: status.bytes,
            bytesTotal: status.bytes,
            shardIndex: status.shardCount,
            shardCount: status.shardCount,
            mbPerSec: 0,
            currentFile: '',
          });
        }
        return loaded;
      }
    }

    const emit = (payload) => {
      if (typeof onProgress === 'function') {
        try { onProgress(payload); } catch { /* ignore UI listener error */ }
      }
    };

    emit({
      modelId,
      phase: 'manifest',
      fromCache: false,
      bytesLoaded: 0,
      bytesTotal: MODELS[modelId]?.approxBytes || 0,
      shardIndex: 0,
      shardCount: 0,
      mbPerSec: 0,
      currentFile: MANIFEST_FILE,
    });

    const manifest = await this._fetchManifest();
    const modelBase = normalizeBaseUrl(baseUrl);
    const entries = parseManifestFiles(manifest);
    await this._writeJson(modelId, MANIFEST_FILE, manifest);

    // The speech model comes as one GGUF; its engine files are made while it downloads.
    const gguf = manifest.gguf ? new GgufModel(`${modelBase}/${encodeURIComponent(manifest.gguf.file)}`, manifest) : null;

    const shardTotalCount = entries.filter((e) => e.kind === 'shard' || e.kind === 'file').length || entries.length;
    const totalBytes = entries.reduce((s, e) => s + (e.download || e.bytes || 0), 0);

    // Check which shards are already cached & valid for seamless resume!
    const missing = [];
    let alreadyLoadedBytes = 0;
    let completedCount = 0;

    for (const entry of entries) {
      if (!forceRefresh && (await this._verifyCachedEntry(modelId, entry))) {
        const meta = await this._getFileMeta(modelId, entry.file);
        alreadyLoadedBytes += entry.download || entry.bytes || meta.size;
        completedCount++;
      } else {
        missing.push(entry);
      }
    }

    let downloadedBytes = 0;
    const startTs = performance.now();
    let lastEmitTs = 0;
    const activeFiles = new Set();

    const emitProgress = (phase, currentFile, force = false) => {
      const now = performance.now();
      if (!force && now - lastEmitTs < 80) return;
      lastEmitTs = now;
      const elapsedSec = Math.max((now - startTs) / 1000, 0.001);
      const mbPerSec = downloadedBytes > 0 ? downloadedBytes / (1024 * 1024) / elapsedSec : 0;
      const bytesLoaded = Math.min(alreadyLoadedBytes + downloadedBytes, totalBytes || (alreadyLoadedBytes + downloadedBytes));
      emit({
        modelId,
        phase,
        fromCache: false,
        bytesLoaded,
        bytesTotal: Math.max(totalBytes, bytesLoaded),
        shardIndex: Math.min(completedCount, shardTotalCount),
        shardCount: shardTotalCount,
        mbPerSec: Number(mbPerSec.toFixed(2)),
        currentFile: currentFile || Array.from(activeFiles)[0] || '',
      });
    };

    emitProgress('downloading', missing[0]?.file || '', true);

    // Worker pool with bounded concurrency (default 2-way parallel)
    const workerCount = Math.max(1, Math.min(concurrency, missing.length || 1));
    let cursor = 0;

    const runWorker = async () => {
      while (cursor < missing.length) {
        if (signal?.aborted) {
          throw new DOMException('Model download cancelled', 'AbortError');
        }
        const entry = missing[cursor++];
        activeFiles.add(entry.file);
        let entryDownloaded = 0;
        const url = `${modelBase}/${encodeURIComponent(entry.file)}`;
        try {
          const opts = {
            signal,
            onChunk: (chunkBytes) => {
              entryDownloaded += chunkBytes;
              downloadedBytes += chunkBytes;
              emitProgress('downloading', entry.file, false);
            },
          };
          const data = gguf ? await gguf.file(entry, opts) : await fetchBufferWithProgress(url, opts);

          if (entry.bytes > 0 && data.byteLength !== entry.bytes) {
            throw new Error(
              `Size mismatch for ${entry.file}: expected ${entry.bytes} bytes, got ${data.byteLength}`
            );
          }

          if (entry.sha256) {
            emitProgress('verifying', entry.file, true);
            const actualHash = await sha256Hex(data);
            if (actualHash !== entry.sha256) {
              throw new Error(
                `SHA-256 mismatch for ${entry.file}: expected ${entry.sha256.slice(0, 12)}…, got ${actualHash.slice(0, 12)}…`
              );
            }
          }

          // Persist verified shard immediately so partial downloads resume cleanly on retry
          await this._writeFile(modelId, entry.file, data);
          completedCount++;
          emitProgress('downloading', entry.file, true);
        } catch (err) {
          // Roll back downloadedBytes accounting for failed entry
          downloadedBytes = Math.max(0, downloadedBytes - entryDownloaded);
          throw err;
        } finally {
          activeFiles.delete(entry.file);
        }
      }
    };

    if (missing.length > 0) {
      await Promise.all(Array.from({ length: workerCount }, () => runWorker()));
    }

    await this._writeJson(modelId, READY_MARKER, {
      modelId,
      format: manifest.format || 'asr-web-v1',
      updatedAt: new Date().toISOString(),
      source: modelBase,
      totalBytes: totalBytes || (alreadyLoadedBytes + downloadedBytes),
    });

    const loaded = await this.loadCachedModel(modelId);
    loaded.fromCache = missing.length === 0;

    emit({
      modelId,
      phase: 'ready',
      fromCache: loaded.fromCache,
      bytesLoaded: loaded.totalBytes || (alreadyLoadedBytes + downloadedBytes),
      bytesTotal: loaded.totalBytes || (alreadyLoadedBytes + downloadedBytes),
      shardIndex: shardTotalCount,
      shardCount: shardTotalCount,
      mbPerSec: 0,
      currentFile: '',
    });

    return loaded;
  }

  /* -------------------------- Local Folder Import -------------------------- */

  /**
   * Import a folder with the speech model's GGUF from either:
   *   - FileSystemDirectoryHandle (window.showDirectoryPicker())
   *   - FileList / Array<File> (<input type="file" webkitdirectory>)
   */
  async importLocalFolder(modelId = DEFAULT_MODEL_ID, source, { onProgress = null, signal = undefined } = {}) {
    await this.init();
    const fileMap = await this._collectLocalFiles(source);
    const manifest = await this._fetchManifest();
    const name = manifest.gguf.file;
    const path = [...fileMap.keys()].find((k) => k === name || k.endsWith(`/${name}`));
    if (!path) throw new Error(`No ${name} in the selected folder`);
    const gguf = new GgufModel(await fileMap.get(path)(), manifest);
    const entries = parseManifestFiles(manifest);
    const totalBytes = entries.reduce((s, e) => s + (e.bytes || 0), 0);

    await this._writeJson(modelId, MANIFEST_FILE, manifest);

    let loadedBytes = 0;
    for (let i = 0; i < entries.length; i++) {
      if (signal?.aborted) {
        throw new DOMException('Local import cancelled', 'AbortError');
      }
      const entry = entries[i];
      if (onProgress) {
        onProgress({
          modelId,
          phase: 'verifying',
          fromCache: false,
          bytesLoaded: loadedBytes,
          bytesTotal: totalBytes || loadedBytes,
          shardIndex: i,
          shardCount: entries.length,
          mbPerSec: 0,
          currentFile: entry.file,
        });
      }
      const data = await gguf.file(entry);
      if (entry.bytes > 0 && data.byteLength !== entry.bytes) {
        throw new Error(`Size mismatch for ${entry.file}: expected ${entry.bytes}, got ${data.byteLength}`);
      }
      if (entry.sha256) {
        const digest = await sha256Hex(data);
        if (digest !== entry.sha256) {
          throw new Error(`SHA-256 mismatch for local file ${entry.file}`);
        }
      }
      await this._writeFile(modelId, entry.file, data);
      loadedBytes += data.byteLength;
    }

    await this._writeJson(modelId, READY_MARKER, {
      modelId,
      format: manifest.format || 'asr-web-v1',
      updatedAt: new Date().toISOString(),
      source: 'local-folder',
      totalBytes: loadedBytes,
    });

    if (onProgress) {
      onProgress({
        modelId,
        phase: 'ready',
        fromCache: false,
        bytesLoaded: loadedBytes,
        bytesTotal: loadedBytes,
        shardIndex: entries.length,
        shardCount: entries.length,
        mbPerSec: 0,
        currentFile: '',
      });
    }

    return this.loadCachedModel(modelId);
  }

  async _collectLocalFiles(source) {
    const map = new Map();
    if (!source) throw new Error('No folder or files provided');

    // FileSystemDirectoryHandle
    if (typeof source.entries === 'function' && source.kind === 'directory') {
      const walk = async (dirHandle, relPrefix) => {
        for await (const [name, handle] of dirHandle.entries()) {
          const rel = relPrefix ? `${relPrefix}/${name}` : name;
          if (handle.kind === 'file') {
            map.set(rel, () => handle.getFile());
          } else if (handle.kind === 'directory' && relPrefix.split('/').length < 3) {
            await walk(handle, rel);
          }
        }
      };
      await walk(source, '');
      return map;
    }

    // FileList or Array<File>
    const arr = Array.from(source);
    for (const file of arr) {
      const rel = (file.webkitRelativePath || file.name || '').replace(/\\/g, '/').replace(/^\/+/, '');
      if (!rel) continue;
      map.set(rel, () => file);
    }
    return map;
  }
}
