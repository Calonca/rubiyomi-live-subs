/**
 * gguf.js — reads our one GGUF file and gives the engine's files (engine/pack/web_format.md) back.
 *
 * The file is transcribe.cpp's layout for Cohere Transcribe 2 Nano, so other programs open it
 * too. `model.json` in the extension names the file and holds the SHA-256 of its head (checked
 * here) and of every engine file made from it (checked by model_cache.js), so a damaged,
 * incomplete or different file never gets through. This is not a general GGUF reader.
 *
 * One engine file is made at a time from a stretch of the GGUF, a few rows of a matrix at a
 * time as they arrive. The word-timing heads at the end of the file are never downloaded.
 */

const BATCH = 1 << 20; // about this many bytes of a matrix are converted at once
// The kinds of numbers in the file: 32-bit float, Q4_1, Q8_0, BF16.
const BYTES_PER_32 = { 0: 128, 3: 20, 8: 34, 30: 64 };
const CONVERT = { 3: q4, 8: q8, 30: subLin };

/* ------------------------------ Names ------------------------------ */

// The GGUF tensors an engine matrix is made of, one below the other.
function partsOf(name) {
  const fixed = { 'mm_proj.w': ['enc_dec_proj'], 'embed.w': ['dec.embed.token'], 'sub.lin.w': ['enc.pre_encode.out'] }[name];
  if (fixed) return fixed.map((n) => `${n}.weight`);
  const [, side, l, what] = /^(enc|dec)\.(\d+)\.(\w+)\.w$/.exec(name);
  const enc = {
    ff1_gu: ['ff1.gate_proj', 'ff1.up_proj'], ff1_down: ['ff1.down_proj'], ff2_gu: ['ff2.gate_proj', 'ff2.up_proj'], ff2_down: ['ff2.down_proj'],
    attn_qkv: ['attn.linear_q', 'attn.linear_k', 'attn.linear_v'], attn_o: ['attn.linear_out'], conv_pw1: ['conv.pointwise1'], conv_pw2: ['conv.pointwise2'],
  };
  const dec = {
    self_qkv: ['self_attn.q', 'self_attn.k', 'self_attn.v'], self_o: ['self_attn.out'], cross_kv: ['cross_attn.k', 'cross_attn.v'],
    cross_q: ['cross_attn.q'], cross_o: ['cross_attn.out'], mlp_gu: ['ffn.gate_proj', 'ffn.up_proj'], mlp_down: ['ffn.down_proj'],
  };
  return (side === 'enc' ? enc : dec)[what].map((n) => `${side}.blocks.${l}.${n}.weight`);
}

// The same for the small tensors that stay 32-bit floats.
function smallPartsOf(name) {
  let m = /^sub\.[a-z]+(\d+)\.([wb])$/.exec(name);
  if (m) return [`enc.pre_encode.conv.${m[1]}.${m[2] === 'w' ? 'weight' : 'bias'}`];
  if (name === 'sub.lin.b') return ['enc.pre_encode.out.bias'];
  if (name === 'enc.out_norm.w') return ['enc.final_norm.weight'];
  if (name === 'dec.final_norm.w') return ['dec.final_norm.weight'];
  m = /^(enc|dec)\.(\d+)\.(\w+)\.([wb])$/.exec(name);
  const p = `${m[1]}.blocks.${m[2]}.`;
  if (m[4] === 'b') return partsOf(name.replace(/b$/, 'w')).map((n) => n.replace(/weight$/, 'bias'));
  const same = { q_norm: 'attn.q_norm', k_norm: 'attn.k_norm', input_ln: 'norm_self', post_attn_ln: 'norm_cross', final_ln: 'norm_ff',
    self_q_norm: 'self_attn.q_norm', self_k_norm: 'self_attn.k_norm', cross_q_norm: 'cross_attn.q_norm', cross_k_norm: 'cross_attn.k_norm' };
  return [`${p}${same[m[3]] || m[3]}.weight`];
}

/* ------------------------------ Header ------------------------------ */

// The tokens, their kinds and the place of every tensor. Only what this file uses is understood.
function parseHeader(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const td = new TextDecoder();
  let p = 8; // after "GGUF" and the version
  const u32 = () => dv.getUint32((p += 4) - 4, true);
  const u64 = () => Number(dv.getBigUint64((p += 8) - 8, true));
  const skipStr = () => { const n = u64(); p += n; };
  const str = () => { const n = u64(); return td.decode(u8.subarray(p, (p += n))); };
  const nTensors = u64();
  const nKeys = u64();
  const size = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
  let tokens = null;
  let kinds = null;
  for (let i = 0; i < nKeys; i++) {
    const key = str();
    const type = u32();
    if (type === 8) { skipStr(); continue; }
    if (type !== 9) { p += size[type]; continue; }
    const of = u32();
    const n = u64();
    if (key === 'tokenizer.ggml.token_type') { kinds = Array.from({ length: n }, u32); continue; }
    if (of !== 8) { p += n * size[of]; continue; }
    if (key === 'tokenizer.ggml.tokens') tokens = Array.from({ length: n }, str);
    else for (let k = 0; k < n; k++) skipStr();
  }
  const tensors = new Map();
  for (let i = 0; i < nTensors; i++) {
    const name = str();
    const dims = Array.from({ length: u32() }, u64);
    const type = u32();
    const offset = u64();
    const rows = dims.slice(1).reduce((a, b) => a * b, 1);
    tensors.set(name, { type, rows, offset, bytes: (dims[0] * rows / 32) * BYTES_PER_32[type] });
  }
  const start = (p + 31) & ~31;
  for (const t of tensors.values()) t.offset += start;
  return { tokens, kinds, tensors };
}

/* ------------------------------ Bytes in order ------------------------------ */

/** Bytes start..end of the file, from the web or from a local File, in pieces as asked for. */
export class ByteStream {
  constructor(source, start, end, { signal, onChunk } = {}) {
    Object.assign(this, { source, at: start, end, signal, onChunk, chunk: null, used: 0 });
  }

  async _open() {
    if (typeof this.source !== 'string') {
      this.reader = this.source.slice(this.at, this.end).stream().getReader();
      return;
    }
    const r = await fetch(this.source, { signal: this.signal, cache: 'no-store', headers: { Range: `bytes=${this.at}-${this.end - 1}` } });
    if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${this.source}`);
    this.reader = r.body.getReader();
    // A server that doesn't know ranges sends the file from its start.
    if (r.status !== 206) this.skip = this.at;
  }

  /** The next n bytes, in a buffer of their own (aligned). */
  async take(n) {
    if (!this.reader) await this._open();
    const out = new Uint8Array(n);
    let have = 0;
    while (have < n) {
      if (!this.chunk || this.used === this.chunk.length) {
        const { done, value } = await this.reader.read();
        if (done) throw new Error('The download ended too early');
        this.chunk = value;
        this.used = 0;
        if (this.skip) {
          this.used = Math.min(this.skip, value.length);
          this.skip -= this.used;
        }
        this.onChunk?.(value.length - this.used);
        continue;
      }
      const k = Math.min(n - have, this.chunk.length - this.used);
      out.set(this.chunk.subarray(this.used, this.used + k), have);
      this.used += k;
      have += k;
    }
    this.at += n;
    return out;
  }

  async close() {
    await this.reader?.cancel().catch(() => {});
  }
}

/* ------------------------------ Weights ------------------------------ */

const low = (x) => {
  x &= 0x0f0f0f0f;
  x = (x | (x >>> 4)) & 0x00ff00ff;
  return (x | (x >>> 8)) & 0xffff;
};

// Two Q4_1 blocks of 32 (scale, offset, the first 16 weights in the low halves of 16 bytes and
// the next 16 in the high halves) make one group of 64 with the same scale and offset; four
// groups make a block of 256 (4 scales, 4 offsets, the weights in order).
function q4(from, to) {
  const a = new Uint32Array(from.buffer);
  const b = new Uint32Array(to.buffer, to.byteOffset, to.byteLength / 4);
  for (let i = 0, o = 0; i < a.length; i += 40, o += 36) {
    const s0 = a[i], s1 = a[i + 10], s2 = a[i + 20], s3 = a[i + 30];
    b[o] = (s0 & 0xffff) | (s1 << 16);
    b[o + 1] = (s2 & 0xffff) | (s3 << 16);
    b[o + 2] = (s0 >>> 16) | (s1 & 0xffff0000);
    b[o + 3] = (s2 >>> 16) | (s3 & 0xffff0000);
    for (let k = 0; k < 8; k++) {
      const x = i + k * 5 + 1;
      const y = o + 4 + k * 4;
      b[y] = low(a[x]) | (low(a[x + 1]) << 16);
      b[y + 1] = low(a[x + 2]) | (low(a[x + 3]) << 16);
      b[y + 2] = low(a[x] >>> 4) | (low(a[x + 1] >>> 4) << 16);
      b[y + 3] = low(a[x + 2] >>> 4) | (low(a[x + 3] >>> 4) << 16);
    }
  }
}

// Eight Q8_0 blocks (scale, 32 weights) make a block of 256 (8 scales, 256 weights).
function q8(from, to) {
  for (let i = 0, o = 0; i < from.length; i += 272, o += 272) {
    for (let k = 0; k < 8; k++) {
      const x = i + k * 34;
      to[o + k * 2] = from[x];
      to[o + k * 2 + 1] = from[x + 1];
      const y = o + 16 + k * 32 - x - 2;
      for (let j = x + 2; j < x + 34; j++) to[y + j] = from[j];
    }
  }
}

// The nearest half-precision number to v (positive, ties to even), and its bits. Up to 2^-13
// they are multiples of 2^-24; from there each doubling of v doubles the step.
function half(v) {
  let step = 2 ** -24;
  let bits = 0;
  while (v >= step * 2048) { step *= 2; bits += 1024; }
  const n = even(v / step);
  return [n * step, bits + n];
}
function even(x) {
  const r = Math.round(x);
  return r - x === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// The subsampler's last matrix: our engine has its columns as (frequency, channel), the
// original as (channel, frequency), so its 8-bit groups are made here from the original values.
function subLin(from, to) {
  const x = new Uint16Array(from.buffer);
  const row = new Float32Array(4096);
  const bits = new Uint32Array(row.buffer);
  const ints = new Int8Array(to.buffer, to.byteOffset, to.byteLength);
  for (let r = 0, o = 0; r < x.length; r += 4096) {
    for (let c = 0; c < 256; c++) for (let f = 0; f < 16; f++) bits[f * 256 + c] = x[r + c * 16 + f] << 16;
    for (let b = 0; b < 4096; b += 256, o += 272) {
      for (let k = 0; k < 8; k++) {
        const g = row.subarray(b + k * 32, b + k * 32 + 32);
        let max = 0;
        for (const v of g) max = Math.max(max, Math.abs(v));
        const [d, h] = half(Math.fround(max / 127));
        to[o + k * 2] = h & 255;
        to[o + k * 2 + 1] = h >> 8;
        const inv = d > 0 ? Math.fround(1 / d) : 0;
        for (let j = 0; j < 32; j++) ints[o + 16 + k * 32 + j] = Math.max(-127, Math.min(127, even(Math.fround(g[j] * inv))));
      }
    }
  }
}

/* ------------------------------ The file ------------------------------ */

export class GgufModel {
  /** source: the file's address or a File. manifest: model.json. */
  constructor(source, manifest) {
    this.source = source;
    this.manifest = manifest;
    this._start = null;
  }

  /** One engine file: an entry of parseManifestFiles(). */
  file(entry, opts) {
    return entry.kind === 'meta' ? this._meta(opts) : this._shard(entry.shardIndex, opts);
  }

  // The header and the small tensors (5 MB), read once.
  _head(opts) {
    const { head_bytes: size, head_sha256: sha256, file } = this.manifest.gguf;
    this._start ??= (async () => {
      const s = new ByteStream(this.source, 0, size, opts);
      try {
        const bytes = await s.take(size);
        const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
        if (Array.from(hash, (b) => b.toString(16).padStart(2, '0')).join('') !== sha256) {
          throw new Error(`${file} is not the version this extension needs, or it is damaged`);
        }
        return { bytes, ...parseHeader(bytes) };
      } finally {
        await s.close();
      }
    })().catch((e) => { this._start = null; throw e; });
    return this._start;
  }

  _small(head, name) {
    const t = head.tensors.get(name);
    return new Float32Array(head.bytes.slice(t.offset, t.offset + t.bytes).buffer);
  }

  async _shard(index, opts) {
    const head = await this._head(opts);
    const out = new Uint8Array(this.manifest.shards[index].bytes);
    const mine = this.manifest.tensors.filter((t) => t.shard === index);
    for (const t of mine) if (t.dtype === 'f32') this._f32(head, t.name, new Float32Array(out.buffer, t.offset, t.nbytes / 4));
    // The matrices lie one after the other, in the engine's order.
    const parts = mine.filter((t) => t.dtype !== 'f32').map((t) => [t, partsOf(t.name).map((n) => head.tensors.get(n))]);
    const last = parts.at(-1)[1].at(-1);
    const s = new ByteStream(this.source, parts[0][1][0].offset, last.offset + last.bytes, opts);
    try {
      for (const [t, gs] of parts) {
        let at = t.offset;
        const rowOut = t.nbytes / t.shape[0];
        for (const g of gs) {
          if (g.offset > s.at) await s.take(g.offset - s.at); // filling between two matrices
          const rowIn = g.bytes / g.rows;
          const step = Math.floor(BATCH / rowIn);
          for (let r = 0; r < g.rows; r += step) {
            const n = Math.min(step, g.rows - r);
            CONVERT[g.type](await s.take(n * rowIn), out.subarray(at, (at += n * rowOut)));
          }
        }
      }
    } finally {
      await s.close();
    }
    return out;
  }

  _f32(head, name, out) {
    const m = /^enc\.(\d+)\.conv_dw\.([wb])$/.exec(name);
    if (!m) {
      let at = 0;
      for (const n of smallPartsOf(name)) { const v = this._small(head, n); out.set(v, at); at += v.length; }
      return;
    }
    // Our engine has the batch normalisation worked into the convolution before it.
    const get = (n) => this._small(head, `enc.blocks.${m[1]}.conv.${n}`);
    const w = get(m[2] === 'w' ? 'depthwise.weight' : 'depthwise.bias');
    const [g, b, mean, v] = ['weight', 'bias', 'running_mean', 'running_var'].map((n) => get(`bn.${n}`));
    const k = w.length / g.length;
    for (let i = 0; i < g.length; i++) {
      const scale = g[i] / Math.sqrt(v[i] + 1e-5);
      if (m[2] === 'w') for (let j = 0; j < k; j++) out[i * k + j] = w[i * k + j] * scale;
      else out[i] = (w[i] - mean[i]) * scale + b[i];
    }
  }

  // meta.bin: the mel filters and the text of the tokens.
  async _meta(opts) {
    const head = await this._head(opts);
    const mel = this._small(head, 'frontend.mel_filterbank');
    const enc = new TextEncoder();
    const texts = head.tokens.map((t) => {
      const byte = /^<0x([0-9A-F]{2})>$/.exec(t);
      return byte ? Uint8Array.of(parseInt(byte[1], 16)) : enc.encode(t.replaceAll('\u2581', ' '));
    });
    const up = (n) => (n + 255) & ~255;
    const h = this.manifest.hparams;
    const table = up(256 + mel.byteLength);
    const pool = up(table + texts.length * 8);
    const poolBytes = texts.reduce((s, t) => s + t.length, 0);
    const out = new Uint8Array(up(pool + poolBytes));
    const dv = new DataView(out.buffer);
    [0x4d573243, 1, texts.length, h.mel_bins, h.fft_bins, 0, 256, mel.byteLength, table, texts.length * 8, pool, poolBytes].forEach((v, i) => dv.setUint32(i * 4, v, true));
    [h.preemphasis, h.log_zero_guard, h.rms_eps, h.rope_theta].forEach((v, i) => dv.setFloat32(48 + i * 4, v, true));
    out.set(new Uint8Array(mel.buffer), 256);
    let at = 0;
    texts.forEach((t, i) => {
      dv.setUint32(table + i * 8, at, true);
      dv.setUint16(table + i * 8 + 4, t.length, true);
      dv.setUint16(table + i * 8 + 6, head.kinds[i] === 2 || head.kinds[i] === 3 ? 1 : 0, true);
      out.set(t, pool + at);
      at += t.length;
    });
    return out;
  }
}
