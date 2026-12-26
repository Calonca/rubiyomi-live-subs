/**
 * run.mjs — the extension's own engine without a browser: Node, and WebGPU from the npm module
 * `webgpu` (Dawn, the same as in Chrome). For choosing settings and for tests. What needs a real
 * browser (sound of a tab, delay on screen, download, memory) is measured in Chrome.
 *
 *     node tool/run.mjs [--mode ahead|live|both] [--lang ja] [--config '{"spkChange":false}'] --out out.json FILE...
 *
 * FILE: any sound file ffmpeg reads. A name that begins with ja_, en_, it_ ... sets its language.
 * WEBGPU=folder of the npm module, EXT=folder of a built extension (default: ../extension),
 * MODEL_DIR=folder with the model's GGUF. Progress goes to stderr.
 *
 * Live: the sound comes in steps of config.chunkMs. The clock is simulated: it jumps ahead when the
 * engine waits for sound and moves by the real computing time when it works, so `late` (how long
 * after its sound was heard a step was finished) is what it would be in real time.
 */
import { execFileSync } from 'node:child_process';
import { openAsBlob, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { basename, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HOME = homedir();
const EXT = resolve(process.env.EXT || new URL('../extension', import.meta.url).pathname);
const MODEL_DIR = process.env.MODEL_DIR || `${HOME}/.cache/rubiyomi-live-subs/model`;
const WEBGPU = process.env.WEBGPU || `${HOME}/.cache/rubiyomi-live-subs/node_modules/webgpu`;

/* ---------------- What Node does not have ---------------- */

const { create, globals } = await import(pathToFileURL(`${WEBGPU}/index.js`));
Object.assign(globalThis, globals);
const gpu = create(['backend=vulkan']);
Object.defineProperty(globalThis, 'navigator', { value: { gpu }, configurable: true });
// ahead.js waits some seconds before it takes the sound as finished. Nobody is waiting here: once
// everything is transcribed the clock jumps ahead.
const realNow = Date.now;
let jump = 0;
Date.now = () => realNow() + jump;
const netFetch = globalThis.fetch;
globalThis.fetch = async (url, o) => (String(url).startsWith('file:') ? new Response(readFileSync(new URL(url))) : netFetch(url, o));

const pcmOf = (file, rate, extra = []) => {
  const b = execFileSync('ffmpeg', ['-v', 'error', '-i', file, ...extra, '-ar', String(rate), '-f', 'f32le', '-'], { maxBuffer: 2 ** 31 });
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength >> 2);
};

// ahead.js decodes the player's frames with WebCodecs. Here ffmpeg decodes the file, and a "frame"
// is the number of its 20 ms.
const FRAME = 960;
let decoded = null; // { pcm, channels }
globalThis.EncodedAudioChunk = class { constructor(x) { Object.assign(this, x); } };
globalThis.AudioDecoder = class {
  constructor({ output }) { this.output = output; this.state = 'unconfigured'; }
  configure() { this.state = 'configured'; }
  async flush() {}
  close() { this.state = 'closed'; }
  decode(chunk) {
    const { pcm, channels } = decoded;
    const at = new Uint32Array(chunk.data.buffer)[0] * FRAME;
    const n = Math.min(FRAME, pcm.length / channels - at);
    if (n <= 0) return;
    this.output({
      numberOfFrames: n, numberOfChannels: channels, sampleRate: 48000, timestamp: chunk.timestamp, close() {},
      copyTo(out, { planeIndex }) { for (let i = 0; i < n; i++) out[i] = pcm[(at + i) * channels + planeIndex]; },
    });
  }
};

/* ---------------- The extension's own files ---------------- */

const { EngineBridge } = await import(pathToFileURL(`${EXT}/engine_bridge.js`));
const { AheadStream } = await import(pathToFileURL(`${EXT}/ahead.js`));
const { GgufModel } = await import(pathToFileURL(`${EXT}/gguf.js`));

// In place of the browser's store: the same engine files, made from the GGUF on disk.
const cache = {
  async ensureModel() {
    const manifest = JSON.parse(readFileSync(`${EXT}/model.json`));
    const model = new GgufModel(await openAsBlob(`${MODEL_DIR}/${manifest.gguf.file}`), manifest);
    return {
      manifest,
      metaBytes: await model.file({ kind: 'meta' }),
      loadAllShards: () => Promise.all(manifest.shards.map((_, shardIndex) => model.file({ kind: 'shard', shardIndex }))),
    };
  },
};

export async function start(config) {
  const engine = new EngineBridge({
    cache,
    config,
    vadBytes: new Uint8Array(readFileSync(`${EXT}/models/silero_vad_v5_16k.bin`)),
    diarBytes: new Uint8Array(readFileSync(`${EXT}/models/pyannote_seg3_q8.bin`)),
    ctcBytes: new Uint8Array(readFileSync(`${EXT}/models/cohere_nano_ctc_q8f.bin`)),
  });
  await engine.init();
  return engine;
}

export async function live(engine, file) {
  const pcm = pcmOf(file, 16000, ['-ac', '1']);
  const n = Math.round((engine.config.chunkMs * 16000) / 1000);
  const lines = [];
  const late = [];
  const add = (r) => { for (const g of r?.finalizedSegments || []) lines.push({ s: g.start, e: g.end, text: g.text }); };
  await engine.reset();
  let clock = 0;
  for (let i = 0; i < pcm.length; i += n) {
    const heard = (Math.min(pcm.length, i + n) / 16000) * 1000;
    clock = Math.max(clock, heard);
    const t = performance.now();
    const r = await engine.processChunk(pcm.subarray(i, i + n));
    clock += performance.now() - t;
    if (!r?.skippedGpu) late.push(clock - heard);
    add(r);
  }
  add(await engine.finish());
  await engine.reset();
  late.sort((a, b) => a - b);
  return { lines, late: [0.5, 0.95, 1].map((q) => Math.round(late[Math.min(late.length - 1, Math.floor(q * late.length))] ?? 0)) };
}

export async function ahead(engine, file) {
  const channels = Number(execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'a:0', '-show_entries', 'stream=channels', '-of', 'csv=p=0', file], { encoding: 'utf8' }).trim().split(/\D/)[0]);
  decoded = { channels, pcm: pcmOf(file, 48000) };
  const frames = [];
  for (let i = 0; i * FRAME * channels < decoded.pcm.length; i++) frames.push([i * 0.02, Buffer.from(new Uint32Array([i]).buffer).toString('base64')]);
  const pieces = new Map(); // the latest lines of every piece
  const a = new AheadStream({ fork: () => engine.fork(), liveBusy: () => false, onUpdate: (u) => pieces.set(u.piece, u) });
  for (let i = 0; i < frames.length; i += 250) a.push({ codec: 'opus', sampleRate: 48000, channels, description: null, frames: frames.slice(i, i + 250) });
  await a._chain;
  await new Promise((r) => setTimeout(r, 50));
  while (a._queue.length || !a._tailDone || a._running) {
    if (!a._queue.length && !a._running) jump += 5000;
    await new Promise((r) => setTimeout(r, 5));
  }
  await engine.reset();
  const error = a.lastError || undefined;
  await a.destroy();
  return { lines: [...pieces.values()].flatMap((u) => u.lines).map((l) => ({ s: l.s, e: l.e, text: l.text })), error };
}

if (process.argv[1] && realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url))) {
  const args = process.argv.slice(2);
  const option = (name, other) => { const i = args.indexOf(`--${name}`); return i < 0 ? other : args.splice(i, 2)[1]; };
  const mode = option('mode', 'ahead');
  const lang = option('lang', 'ja');
  const config = JSON.parse(option('config', '{}'));
  const outFile = option('out', 'out.json');
  const out = {};
  let t = performance.now();
  const engine = await start({ ...config, lang });
  console.error(`${engine.gpuInfo.summary}, ready in ${Math.round(performance.now() - t)} ms`);
  for (const file of args) {
    const name = basename(file).replace(/\.\w+$/, '');
    await engine.updateConfig({ lang: /^([a-z]{2})_/.exec(name)?.[1] || lang });
    out[name] = {};
    for (const m of mode === 'both' ? ['live', 'ahead'] : [mode]) {
      t = performance.now();
      const r = await (m === 'live' ? live : ahead)(engine, file);
      out[name][m] = { ...r, ms: Math.round(performance.now() - t) };
      console.error(m, name, `${out[name][m].ms} ms`, r.late ? `late ${r.late}` : '', r.error || '');
      writeFileSync(outFile, `${JSON.stringify(out, null, 1)}\n`); // after every file: a long run may be stopped
    }
  }
  console.error(`memory ${Math.round(process.resourceUsage().maxRSS / 1024)} MB at most`);
  process.exit(0);
}
