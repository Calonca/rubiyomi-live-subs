/**
 * pcm-worklet.js — Real-time AudioWorkletProcessor that downmixes tab audio to mono,
 * anti-alias filters & resamples (44.1 / 48 kHz -> 16 kHz) using a precomputed
 * 32-tap polyphase Hann-windowed sinc FIR lookup table (ZERO trig/div in process()!),
 * and batches transferable Float32Array chunks (default 100 ms = 1600 samples).
 *
 * Supports direct MessagePort handoff (SET_OUTPUT_PORT) so PCM chunks transfer straight
 * from the AudioWorklet thread to the dedicated WebGPU/WASM Worker with zero main-thread hops.
 */

const HALF_TAPS = 16; // 32-tap linear-phase windowed-sinc FIR low-pass resampler
const TAPS = HALF_TAPS * 2;
const NUM_PHASES = 128; // 128-phase polyphase LUT (16 KiB) for fractional rates (44.1 kHz)
const PI = Math.PI;

function buildSincKernel(frac, fc) {
  const kernel = new Float32Array(TAPS);
  const fc2 = 2.0 * fc;
  let wSum = 0.0;
  for (let j = 0; j < TAPS; j++) {
    // k = center - HALF_TAPS + 1 + j => dx = (center + frac) - k = frac + HALF_TAPS - 1 - j
    const dx = frac + (HALF_TAPS - 1 - j);
    let sinc;
    if (Math.abs(dx) < 1e-7) {
      sinc = fc2;
    } else {
      const arg = PI * fc2 * dx;
      sinc = Math.sin(arg) / (PI * dx);
    }
    const win = 0.5 * (1.0 + Math.cos((PI * dx) / HALF_TAPS));
    const w = sinc * win;
    kernel[j] = w;
    wSum += w;
  }
  if (wSum > 1e-9) {
    const inv = 1.0 / wSum;
    for (let j = 0; j < TAPS; j++) kernel[j] *= inv;
  }
  return kernel;
}

class PcmResamplerProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options?.processorOptions || {};
    this._inputRate = globalThis.sampleRate || 48000;
    this._targetRate = Number(opts.targetSampleRate) || 16000;
    this._ratio = this._inputRate / this._targetRate;
    // Normalized cutoff safely below 16 kHz Nyquist (0.44 * 16000 = 7040 Hz)
    this._fc = this._ratio > 1.0 ? 0.44 / this._ratio : 0.49;

    // Precompute FIR lookup tables ONCE in constructor (eliminates ~1M sin/cos calls/sec!)
    this._isUnity = Math.abs(this._ratio - 1.0) < 1e-6;
    const nearInt = Math.round(this._ratio);
    this._isIntRatio = !this._isUnity && Math.abs(this._ratio - nearInt) < 1e-5;
    this._intStep = nearInt;
    this._intKernel = null;
    this._polyLut = null;

    if (this._isIntRatio) {
      this._intKernel = buildSincKernel(0.0, this._fc);
    } else if (!this._isUnity) {
      this._polyLut = new Float32Array(NUM_PHASES * TAPS);
      for (let p = 0; p < NUM_PHASES; p++) {
        const k = buildSincKernel(p / NUM_PHASES, this._fc);
        this._polyLut.set(k, p * TAPS);
      }
    }

    const initChunkMs = Number(opts.chunkMs) || 100;
    this._chunkSamples = this._calcChunkSamples(initChunkMs);

    // Pre-allocated input history buffer (prefilled with HALF_TAPS zeros for phase alignment)
    this._histCap = 2048;
    this._hist = new Float32Array(this._histCap);
    this._histLen = HALF_TAPS;
    this._readPos = HALF_TAPS;

    // Output chunk buffer + recycled buffer pool for zero-GC transfer
    this._pool = [];
    this._outBuf = new Float32Array(this._chunkSamples);
    this._outIdx = 0;
    this._rmsSumSq = 0;
    this._seq = 0;
    this._stopped = false;

    // Optional direct MessagePort to Engine Worker (bypasses offscreen main thread)
    this._outPort = this.port;
    this.port.onmessage = (ev) => this._onMessage(ev.data);
  }

  _calcChunkSamples(chunkMs) {
    const clamped = Math.min(250, Math.max(64, Math.round(Number(chunkMs) || 100)));
    return Math.round((this._targetRate * clamped) / 1000);
  }

  _acquireOutBuf() {
    while (this._pool.length > 0) {
      const ab = this._pool.pop();
      if (ab instanceof ArrayBuffer && ab.byteLength === this._chunkSamples * 4) {
        return new Float32Array(ab);
      }
    }
    return new Float32Array(this._chunkSamples);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== 'object') return;
    if (msg.type === 'RECYCLE_BUF' && msg.buffer instanceof ArrayBuffer) {
      if (this._pool.length < 8 && msg.buffer.byteLength === this._chunkSamples * 4) {
        this._pool.push(msg.buffer);
      }
    } else if (msg.type === 'SET_OUTPUT_PORT' && msg.port) {
      this._outPort = msg.port;
      this._outPort.onmessage = (ev) => this._onMessage(ev.data);
    } else if (msg.type === 'SET_CHUNK_MS') {
      const nextLen = this._calcChunkSamples(msg.chunkMs);
      if (nextLen !== this._chunkSamples) {
        this._chunkSamples = nextLen;
        this._pool.length = 0;
        const fresh = new Float32Array(nextLen);
        const keep = Math.min(this._outIdx, nextLen);
        if (keep > 0) fresh.set(this._outBuf.subarray(0, keep), 0);
        this._outBuf = fresh;
        this._outIdx = keep;
      }
    } else if (msg.type === 'FLUSH') {
      this._flushPending();
    } else if (msg.type === 'STOP') {
      this._flushPending();
      this._stopped = true;
    }
  }

  _ensureHistCapacity(extra) {
    if (this._histLen + extra <= this._histCap) return;
    let newCap = this._histCap * 2;
    while (newCap < this._histLen + extra) newCap *= 2;
    const next = new Float32Array(newCap);
    next.set(this._hist.subarray(0, this._histLen), 0);
    this._hist = next;
    this._histCap = newCap;
  }

  _emitFullChunk() {
    const buf = this._outBuf;
    const rms = Math.sqrt(this._rmsSumSq / this._chunkSamples);
    this._outBuf = this._acquireOutBuf();
    this._outIdx = 0;
    this._rmsSumSq = 0;
    this._seq += 1;

    this._outPort.postMessage(
      {
        type: 'PCM_CHUNK',
        pcm: buf,
        sampleRate: this._targetRate,
        inputSampleRate: this._inputRate,
        rms,
        seq: this._seq,
      },
      [buf.buffer]
    );
  }

  _drainResampler() {
    const hist = this._hist;
    const limit = this._histLen - HALF_TAPS;

    if (this._isUnity) {
      let pos = this._readPos | 0;
      while (pos < limit) {
        const y = hist[pos];
        this._outBuf[this._outIdx++] = y;
        this._rmsSumSq += y * y;
        pos += 1;
        if (this._outIdx === this._chunkSamples) this._emitFullChunk();
      }
      this._readPos = pos;
    } else if (this._isIntRatio) {
      // Exact integer ratio fast path (e.g. 48 kHz -> 16 kHz, step = 3): 1 static 32-tap kernel!
      const k = this._intKernel;
      const step = this._intStep;
      let pos = Math.round(this._readPos);
      while (pos < limit) {
        const b = pos - HALF_TAPS + 1;
        const y =
          hist[b + 0] * k[0] + hist[b + 1] * k[1] + hist[b + 2] * k[2] + hist[b + 3] * k[3] +
          hist[b + 4] * k[4] + hist[b + 5] * k[5] + hist[b + 6] * k[6] + hist[b + 7] * k[7] +
          hist[b + 8] * k[8] + hist[b + 9] * k[9] + hist[b + 10] * k[10] + hist[b + 11] * k[11] +
          hist[b + 12] * k[12] + hist[b + 13] * k[13] + hist[b + 14] * k[14] + hist[b + 15] * k[15] +
          hist[b + 16] * k[16] + hist[b + 17] * k[17] + hist[b + 18] * k[18] + hist[b + 19] * k[19] +
          hist[b + 20] * k[20] + hist[b + 21] * k[21] + hist[b + 22] * k[22] + hist[b + 23] * k[23] +
          hist[b + 24] * k[24] + hist[b + 25] * k[25] + hist[b + 26] * k[26] + hist[b + 27] * k[27] +
          hist[b + 28] * k[28] + hist[b + 29] * k[29] + hist[b + 30] * k[30] + hist[b + 31] * k[31];
        this._outBuf[this._outIdx++] = y;
        this._rmsSumSq += y * y;
        pos += step;
        if (this._outIdx === this._chunkSamples) this._emitFullChunk();
      }
      this._readPos = pos;
    } else {
      // Fractional ratio fast path (e.g. 44.1 kHz -> 16 kHz): 128-phase polyphase LUT!
      const lut = this._polyLut;
      const ratio = this._ratio;
      let pos = this._readPos;
      while (pos < limit) {
        const center = pos | 0;
        let phase = ((pos - center) * NUM_PHASES + 0.5) | 0;
        let b = center - HALF_TAPS + 1;
        if (phase >= NUM_PHASES) {
          phase = 0;
          b += 1;
        }
        const ko = phase << 5;
        const y =
          hist[b + 0] * lut[ko + 0] + hist[b + 1] * lut[ko + 1] + hist[b + 2] * lut[ko + 2] + hist[b + 3] * lut[ko + 3] +
          hist[b + 4] * lut[ko + 4] + hist[b + 5] * lut[ko + 5] + hist[b + 6] * lut[ko + 6] + hist[b + 7] * lut[ko + 7] +
          hist[b + 8] * lut[ko + 8] + hist[b + 9] * lut[ko + 9] + hist[b + 10] * lut[ko + 10] + hist[b + 11] * lut[ko + 11] +
          hist[b + 12] * lut[ko + 12] + hist[b + 13] * lut[ko + 13] + hist[b + 14] * lut[ko + 14] + hist[b + 15] * lut[ko + 15] +
          hist[b + 16] * lut[ko + 16] + hist[b + 17] * lut[ko + 17] + hist[b + 18] * lut[ko + 18] + hist[b + 19] * lut[ko + 19] +
          hist[b + 20] * lut[ko + 20] + hist[b + 21] * lut[ko + 21] + hist[b + 22] * lut[ko + 22] + hist[b + 23] * lut[ko + 23] +
          hist[b + 24] * lut[ko + 24] + hist[b + 25] * lut[ko + 25] + hist[b + 26] * lut[ko + 26] + hist[b + 27] * lut[ko + 27] +
          hist[b + 28] * lut[ko + 28] + hist[b + 29] * lut[ko + 29] + hist[b + 30] * lut[ko + 30] + hist[b + 31] * lut[ko + 31];
        this._outBuf[this._outIdx++] = y;
        this._rmsSumSq += y * y;
        pos += ratio;
        if (this._outIdx === this._chunkSamples) this._emitFullChunk();
      }
      this._readPos = pos;
    }

    const drop = Math.floor(this._readPos) - HALF_TAPS;
    if (drop > 0) {
      hist.copyWithin(0, drop, this._histLen);
      this._histLen -= drop;
      this._readPos -= drop;
    }
  }

  _flushPending() {
    this._ensureHistCapacity(HALF_TAPS);
    this._hist.fill(0, this._histLen, this._histLen + HALF_TAPS);
    this._histLen += HALF_TAPS;
    this._drainResampler();

    if (this._outIdx > 0) {
      const partial = this._outBuf.slice(0, this._outIdx);
      const rms = Math.sqrt(this._rmsSumSq / this._outIdx);
      this._outIdx = 0;
      this._rmsSumSq = 0;
      this._seq += 1;
      this._outPort.postMessage(
        {
          type: 'PCM_CHUNK',
          pcm: partial,
          sampleRate: this._targetRate,
          inputSampleRate: this._inputRate,
          rms,
          seq: this._seq,
          flushed: true,
        },
        [partial.buffer]
      );
    }
  }

  process(inputs, outputs) {
    if (this._stopped) return false;

    if (outputs && outputs[0]) {
      for (let c = 0; c < outputs[0].length; c++) {
        outputs[0][c].fill(0);
      }
    }

    const input = inputs && inputs[0];
    if (!input || input.length === 0 || !input[0] || input[0].length === 0) {
      return true;
    }

    const numChannels = input.length;
    const frames = input[0].length;
    this._ensureHistCapacity(frames);

    const dst = this._hist;
    const base = this._histLen;
    if (numChannels === 1) {
      dst.set(input[0], base);
    } else if (numChannels === 2) {
      const ch0 = input[0];
      const ch1 = input[1];
      for (let i = 0; i < frames; i++) {
        dst[base + i] = 0.5 * (ch0[i] + ch1[i]);
      }
    } else {
      const inv = 1.0 / numChannels;
      for (let i = 0; i < frames; i++) {
        let sum = 0.0;
        for (let c = 0; c < numChannels; c++) {
          sum += input[c][i];
        }
        dst[base + i] = sum * inv;
      }
    }

    this._histLen += frames;
    this._drainResampler();
    return true;
  }
}

registerProcessor('pcm-resampler-processor', PcmResamplerProcessor);
