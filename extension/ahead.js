/**
 * ahead.js — look-ahead transcription in the engine worker.
 *
 * The page hands in the audio the site's own player has downloaded ahead of playback
 * (encoded frames with their media time, from ahead_tap.js). Here they are decoded with
 * WebCodecs, mixed to mono, resampled to 16 kHz and transcribed on a second recognition
 * session (EngineBridge.fork) that shares the model and GPU with the live one. The live
 * session always goes first. Every stream sample has an exact media time, so the lines come
 * out placed in video time.
 *
 * Audio is transcribed in whole pieces of 10 to 20 s cut at quiet spots, never at speaker
 * changes or pauses: those only split the text into lines. While a piece is still filling up
 * its lines so far are sent as a draft, replaced when more of it has been heard. The model writes
 * only one language of a piece. On "Automatic", a stretch of it that has voice and no text is heard
 * once more on its own, and its text is kept if it is in another language.
 */

const OUT_RATE = 16000;
// The model can hear 35 s at once, but then it leaves out punctuation in fast talk and quiet voices
// after loud ones. Much under 10 s it lacks context and makes more mistakes.
const PIECE_MAX = 20 * OUT_RATE;
const PIECE_EDGE = 10 * OUT_RATE;   // a piece ends at the quietest half second of its last 10 s
const DRAFT_MIN = 3 * OUT_RATE;     // new audio worth a first version of a piece still filling up
const DRAFT_EAGER = 10 * OUT_RATE;  // this much is worth one even while more keeps coming
const DRAFT_EVERY_MS = 1500;
const IDLE_MS = 400;                // nothing new for this long: the player's buffer is full for now
const END_MS = 3000;                // ... and this long: also the last words before the edge
const TAIL_S = 1;                   // lines this close to the edge may be cut short: held back
const MAX_DECODING = 500;           // frames given to the decoder and not back yet
const CONTEXT_S = 5;                // kept before a seek target, so its first line has context
const VOICE_WIN = 10 * OUT_RATE;    // the speaker-change detector hears 10 s at a time and is not
                                    // trusted in the outer 1.5 s of each window
const VOICE_RIM = 1.5 * OUT_RATE;
const OTHER_MIN = 2 * OUT_RATE;     // a stretch without text this long can hold another language ...
const OTHER_VOICE = 0.99;           // ... if the voice detector is this sure (a crowd mostly stays under it)
const OTHER_TOKENS = 5;             // and this much is said (music gives 1 to 4)
const ASIAN = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/;
const LIVE_FIRST_MS = 150;          // longest look-ahead waits for the live session per GPU step
const GAP_S = 0.08;              // a jump bigger than this starts a new stream
const MAX_QUEUED_S = 120;         // decoded audio waiting; more stays encoded, which takes little memory

const b64ToBytes = (s) => {
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
};

// Windowed-sinc resampler to 16 kHz that keeps its state across calls (one per stream).
export class Resampler {
  constructor(inRate) {
    this.inRate = inRate;
    this.step = inRate / OUT_RATE;               // input samples per output sample
    this.cut = Math.min(1, OUT_RATE / inRate) * 0.92;
    this.half = Math.ceil(8 / this.cut);
    this.buf = new Float32Array(this.half);       // zero history before the start
    this.pos = this.half;                         // next output position, in buf samples
    this.filter = new Float64Array(2 * this.half + 1);
    this.frac = -1;
  }

  push(x) {
    const buf = new Float32Array(this.buf.length + x.length);
    buf.set(this.buf, 0);
    buf.set(x, this.buf.length);
    const out = [];
    const H = this.half;
    const cut = this.cut;
    while (this.pos + H + 1 < buf.length) {
      const c = Math.floor(this.pos);
      const frac = this.pos - c;
      if (frac !== this.frac) {
        // The filter for this position between two samples. From 48 kHz it is always the same one.
        this.frac = frac;
        this.norm = 0;
        for (let k = -H; k <= H; k++) {
          const d = (k - frac) * cut;
          const w = 0.5 + 0.5 * Math.cos((Math.PI * (k - frac)) / (H + 1));
          const h = (d === 0 ? 1 : Math.sin(Math.PI * d) / (Math.PI * d)) * w;
          this.filter[k + H] = h;
          this.norm += h;
        }
      }
      const { filter, norm } = this;
      let acc = 0;
      for (let k = 0; k <= 2 * H; k++) acc += buf[c - H + k] * filter[k];
      out.push(acc / norm);
      this.pos += this.step;
    }
    // Keep what the next outputs still need.
    const keepFrom = Math.max(0, Math.floor(this.pos) - H - 1);
    this.buf = buf.subarray(keepFrom).slice();
    this.pos -= keepFrom;
    return Float32Array.from(out);
  }
}

// The middle of the quietest half second between two samples: a pause between sentences rather
// than a short one inside a word.
function quietest(pcm, from, to) {
  const W = 8000;
  let best = Math.min(to, pcm.length);
  let min = Infinity;
  for (let p = Math.max(0, from); p + W <= Math.min(to, pcm.length); p += W / 5) {
    let e = 0;
    for (let k = p; k < p + W; k++) e += pcm[k] * pcm[k];
    if (e < min) { min = e; best = p + W / 2; }
  }
  return best;
}

export class AheadStream {
  constructor({ fork, liveBusy, onUpdate }) {
    this._fork = fork;
    this._liveBusy = liveBusy;
    this._onUpdate = onUpdate;
    this._side = null;
    this._decoder = null;
    this._decoderKey = '';
    this._queue = [];          // { t, pcm } 16 kHz, in media time
    this._queuedS = 0;
    this._expect = null;       // media time where the decoded audio should continue
    this._resampler = null;
    this._resampleT = 0;       // media time of the resampler's next output sample
    this._stream = null;       // { media0, samples, heardTo, anchors }: samples = where the open piece starts
    this._piece = [];          // audio of the open piece
    this._pieceN = 0;
    this._draftN = 0;          // how much of it the last draft covered
    this._draftSegs = null;
    this._draftAt = 0;
    this._voices = { to: 0, cuts: [] }; // speaker changes in the open piece, looked for up to `to`
    this._audioAt = 0;         // when audio last came in
    this._timer = null;
    this._pieceId = 0;
    this._runId = Math.random().toString(36).slice(2, 8); // pieces of different runs never mix
    this._running = false;
    this._dead = false;
    this._epoch = 0;
    this._resets = 0;
    this._skip = null;         // { seq, t }: a seek to t; audio handed in before it, up to seq, is skipped if well behind t
    this._seq = 0;
  }

  // { codec: 'opus' | 'aac', sampleRate, channels, description (base64 or null), frames: [[t, base64]] }
  push(msg) {
    if (this._dead || !Array.isArray(msg.frames) || !msg.frames.length) return;
    // In order: a new decoder waits until the old one has handed over all its audio.
    const at = { seq: ++this._seq, resets: this._resets };
    this._chain = (this._chain || Promise.resolve()).then(() => this._pushNow(msg, at)).catch((e) => this._fail('decode', e));
  }

  async _pushNow(msg, at) {
    const old = () => this._dead || at.resets !== this._resets;
    // Room first: a player may load much faster than the sound is transcribed.
    while (!old() && (this._queuedS > MAX_QUEUED_S || this._decoder?.decodeQueueSize > MAX_DECODING)) await new Promise((r) => setTimeout(r, 50));
    if (old()) return;
    if (this._skip && at.seq <= this._skip.seq && msg.frames.at(-1)[0] < this._skip.t - CONTEXT_S) return;
    const key = `${msg.codec}|${msg.sampleRate}|${msg.channels}|${msg.description || ''}`;
    if (!this._decoder || this._decoderKey !== key || this._decoder.state === 'closed') await this._openDecoder(msg, key);
    for (const [t, data] of msg.frames) {
      // A jump in the frame times (a seek, lost bytes): decoders number their output on from
      // the previous frame, so a new decoder starts there and the gap stays a gap.
      const last = this._lastIn;
      if (last && (t < last.t - 0.001 || t - last.t > Math.max(0.1, 3 * last.d))) await this._openDecoder(msg, key);
      this._lastIn = { t, d: last && t > last.t ? Math.min(0.2, t - last.t) : (last ? last.d : 0.02) };
      try {
        this._decoder.decode(new EncodedAudioChunk({ type: 'key', timestamp: Math.round(t * 1e6), data: b64ToBytes(data) }));
      } catch { /* a bad frame: skip it */ }
    }
  }

  // 16 kHz PCM with the media time of its first sample (ahead_file.js: Int16, base64).
  pushPcm(t, b64) {
    if (this._dead) return;
    const bytes = b64ToBytes(b64);
    const i16 = new Int16Array(bytes.buffer, 0, bytes.length >> 1);
    const pcm = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) pcm[i] = i16[i] / 32768;
    if (this._expect == null || Math.abs(t - this._expect) > GAP_S) this._queue.push({ t, pcm: null });
    this._expect = t + pcm.length / OUT_RATE;
    this._queue.push({ t, pcm });
    this._queuedS += pcm.length / OUT_RATE;
    this._kick();
  }

  async _openDecoder(msg, key) {
    const old = this._decoder;
    this._decoder = null;
    if (old && old.state === 'configured') {
      try { await old.flush(); } catch { /* ignore */ }
    }
    try { old?.close(); } catch { /* ignore */ }
    if (this._dead) return;
    this._decoderKey = key;
    const config = msg.codec === 'aac'
      ? { codec: 'mp4a.40.2', sampleRate: msg.sampleRate, numberOfChannels: msg.channels }
      : { codec: 'opus', sampleRate: 48000, numberOfChannels: msg.channels || 2 };
    if (msg.description) config.description = b64ToBytes(msg.description);
    this._decoder = new AudioDecoder({
      output: (data) => this._onAudio(data),
      error: (e) => { this._decoderKey = ''; this._fail('decoder', e); },
    });
    this._decoder.configure(config);
  }

  _onAudio(data) {
    try {
      const n = data.numberOfFrames;
      const ch = data.numberOfChannels;
      const rate = data.sampleRate;
      const t = data.timestamp / 1e6;
      const mono = new Float32Array(n);
      const plane = new Float32Array(n);
      for (let c = 0; c < ch; c++) {
        data.copyTo(plane, { planeIndex: c, format: 'f32-planar' });
        for (let i = 0; i < n; i++) mono[i] += plane[i] / ch;
      }
      if (this._expect == null || Math.abs(t - this._expect) > GAP_S || !this._resampler || this._resampler.inRate !== rate) {
        this._resampler = new Resampler(rate);
        this._resampleT = t;
        this._queue.push({ t, pcm: null }); // marks a new stream
      }
      // Small gaps or overlaps between segments: keep the pieces' media time true to the frames.
      else if (Math.abs(t - this._expect) > 0.001) this._resampleT += t - this._expect;
      this._expect = t + n / rate;
      const pcm = this._resampler.push(mono);
      if (pcm.length) {
        this._queue.push({ t: this._resampleT, pcm });
        this._resampleT += pcm.length / OUT_RATE;
        this._queuedS += pcm.length / OUT_RATE;
      }
    } finally {
      data.close();
    }
    this._kick();
  }

  _kick() {
    if (this._running || this._dead) return;
    clearTimeout(this._timer);
    this._running = true;
    this._run().catch((e) => this._fail('recognition', e)).finally(() => {
      this._running = false;
      if (this._dead) return;
      if (this._queue.length) this._kick();
      // Come back for a draft once the audio stops coming.
      else if (this._pieceN && !this._tailDone) this._timer = setTimeout(() => this._kick(), IDLE_MS / 2);
    });
  }

  async _run() {
    const epoch = this._epoch;
    const gone = () => this._dead || epoch !== this._epoch;
    if (!this._side) this._side = await this._fork();
    while (!gone()) {
      // Take what is queued, up to one full piece or the start of a new stream.
      while (this._queue.length && this._queue[0].pcm && this._pieceN < PIECE_MAX) {
        const q = this._queue.shift();
        this._queuedS -= q.pcm.length / OUT_RATE;
        if (!this._stream) this._newStream(q.t);
        this._anchor(this._stream.samples + this._pieceN, q.t);
        this._piece.push(q.pcm);
        this._pieceN += q.pcm.length;
        this._audioAt = Date.now();
        this._tailDone = false;
      }
      const next = this._queue[0];
      if (this._pieceN >= PIECE_MAX) {
        await this._transcribe({ gone });
      } else if (next && !next.pcm) {
        // The stream ends here: what is left is its last piece.
        if (this._pieceN) await this._transcribe({ gone, end: true });
        if (gone()) return;
        this._queue.shift();
        this._newStream(next.t);
      } else {
        const now = Date.now();
        const idle = now - this._audioAt;
        const fresh = this._pieceN - this._draftN;
        if ((fresh >= DRAFT_MIN && idle >= IDLE_MS) || (fresh >= DRAFT_EAGER && now - this._draftAt >= DRAFT_EVERY_MS)) {
          await this._transcribe({ gone, draft: true });
        } else if (this._pieceN && idle >= END_MS && !this._tailDone) {
          await this._transcribe({ gone, draft: true, tail: true });
          this._tailDone = true;
        } else return;
      }
    }
  }

  // One GPU step over the open piece. A draft leaves the piece open; otherwise it is done and
  // what follows its cut starts the next one.
  async _transcribe({ gone, draft = false, tail = false, end = false }) {
    const st = this._stream;
    const all = new Float32Array(this._pieceN);
    let off = 0;
    for (const p of this._piece) { all.set(p, off); off += p.length; }
    const cut = draft || end ? all.length : quietest(all, PIECE_MAX - PIECE_EDGE, PIECE_MAX);
    const from = Date.now();
    while (this._liveBusy() && !gone() && Date.now() - from < LIVE_FIRST_MS) await new Promise((r) => setTimeout(r, 10));
    if (gone()) return;
    let segs = this._draftSegs;
    if (!segs || this._draftN !== cut) {
      await this._findVoices(all, gone);
      if (gone()) return;
      segs = await this._recognize(all.subarray(0, cut), st.samples, gone);
      if (gone()) return;
      if (this._side.config?.lang === 'auto') segs = await this._otherLanguages(all.subarray(0, cut), st.samples, segs, gone);
      if (gone()) return;
    }
    this._draftSegs = segs;
    const base = st.samples / OUT_RATE;
    const to = base + cut / OUT_RATE;
    let lines = segs.filter((g) => g.text && g.end > g.start);
    let heard = to;
    if (draft && !tail) {
      const held = lines.findIndex((g) => g.end > to - TAIL_S);
      heard = to - TAIL_S / 2;
      if (held >= 0) {
        heard = Math.max(base, Math.min(heard, lines[held].start - 0.05));
        lines = lines.slice(0, held);
      }
    }
    lines = lines.map((g) => ({ text: g.text, s: this._mediaAt(g.start), e: this._mediaAt(g.end), lang: g.language }));
    st.heardTo = Math.max(st.heardTo, this._mediaAt(heard));
    this._onUpdate({ lines, from: st.media0, heardTo: st.heardTo, piece: `${this._runId}-${this._pieceId}`, pieceFrom: this._mediaAt(base), draft });
    if (draft) {
      this._draftN = cut;
      this._draftAt = Date.now();
      return;
    }
    const rest = all.slice(cut);
    this._piece = rest.length ? [rest] : [];
    this._pieceN = rest.length;
    this._draftN = 0;
    this._draftSegs = null;
    this._pieceId++;
    st.samples += cut;
    this._voices = { to: Math.max(0, this._voices.to - cut), cuts: this._voices.cuts.map((c) => c - cut).filter((c) => c > 0) };
  }

  // Speaker changes in the open piece, found window by window as it fills up (each a short
  // step, so live captions get their turn in between). The last window may be cut short and
  // is looked at again when there is more.
  async _findVoices(pcm, gone) {
    if (!this._side.hasNeuralDiar) return;
    const v = this._voices;
    v.cuts = v.cuts.filter((c) => c < v.to);
    for (;;) {
      const at = Math.max(0, v.to - VOICE_RIM);
      const whole = at + VOICE_WIN <= pcm.length;
      const a = whole ? at : Math.max(0, pcm.length - VOICE_WIN);
      const lo = v.to;
      const hi = whole ? a + VOICE_WIN - VOICE_RIM : pcm.length;
      for (const c of this._side.findSpeakerCuts(pcm.slice(a, a + VOICE_WIN))) {
        const x = a + c;
        if (x >= lo && x < hi && !v.cuts.some((o) => Math.abs(o - x) < 0.45 * OUT_RATE)) v.cuts.push(x);
      }
      if (!whole) break;
      v.to = hi;
      await new Promise((r) => setTimeout(r, 0));
      if (gone()) return;
    }
    v.cuts.sort((x, y) => x - y);
  }

  // The model sometimes gets stuck repeating itself on a piece; half the piece at a time gets
  // it out. Speech has well under 12 tokens per second.
  async _recognize(pcm, start, gone) {
    const at = start - this._stream.samples;
    const cuts = this._voices.cuts.map((c) => c - at).filter((c) => c > 0 && c < pcm.length);
    const r = await this._side.transcribePiece(pcm, start, cuts, { language: this._side.config?.lang === 'auto' });
    if (gone() || pcm.length < 8 * OUT_RATE || r.tokens < 30 + (12 * pcm.length) / OUT_RATE) return r.segments.map((g) => ({ ...g, language: r.language }));
    const mid = quietest(pcm, Math.floor(pcm.length / 2) - 2 * OUT_RATE, Math.floor(pcm.length / 2) + 2 * OUT_RATE);
    const a = await this._recognize(pcm.subarray(0, mid), start, gone);
    return gone() ? a : [...a, ...await this._recognize(pcm.subarray(mid), start + mid, gone)];
  }

  // The lines with what the model left out in another language, see the top. Silence costs
  // nothing: the voice detector stops it before the GPU.
  async _otherLanguages(pcm, start, segs, gone) {
    const lines = segs.filter((g) => g.text);
    if (!lines.length) return segs;
    const out = [];
    let before = null;
    let at = start;
    for (const g of [...lines, { start: (start + pcm.length) / OUT_RATE }]) {
      const to = Math.round(g.start * OUT_RATE);
      if (to - at >= OTHER_MIN) {
        const r = await this._side.transcribePiece(pcm.subarray(at - start, to - start), at, [], { minVoice: OTHER_VOICE, language: true });
        if (gone()) return segs;
        // The language heard in a piece can be the one that was left out: the letters tell, too.
        const beside = before || g;
        const other = r.language && (r.language !== beside.language || ASIAN.test(r.segments[0]?.text) !== ASIAN.test(beside.text));
        if (other && r.tokens >= OTHER_TOKENS && r.tokens < 30 + (12 * (to - at)) / OUT_RATE) out.push(...r.segments.map((x) => ({ ...x, language: r.language })));
      }
      if (g.text) out.push((before = g));
      at = Math.max(at, Math.round((g.end || 0) * OUT_RATE));
    }
    return out;
  }

  _newStream(t) {
    this._stream = { media0: t, samples: 0, heardTo: t, anchors: [{ s: 0, t }] };
    this._piece = [];
    this._pieceN = 0;
    this._draftN = 0;
    this._draftSegs = null;
    this._voices = { to: 0, cuts: [] };
    this._tailDone = false;
    this._pieceId++;
  }

  // Media time of a session sample: from the last anchor before it (pieces carry their media
  // time, so small gaps and overlaps between the player's segments do not add up).
  _mediaAt(sec) {
    const st = this._stream;
    const at = sec * OUT_RATE;
    let a = st.anchors[0];
    for (const b of st.anchors) { if (b.s <= at) a = b; else break; }
    return a.t + (at - a.s) / OUT_RATE;
  }

  _anchor(sample, t) {
    const st = this._stream;
    if (Math.abs(this._mediaAt(sample / OUT_RATE) - t) > 0.02) {
      st.anchors.push({ s: sample, t });
      if (st.anchors.length > 2000) st.anchors.splice(1, 1000);
    }
  }

  // Failures are kept (state()) and logged, not swallowed: a stalled look-ahead shows why.
  _fail(where, e) {
    this.lastError = { where, message: String(e?.message || e), at: Date.now() };
    try { console.warn('[Rubiyomi look-ahead]', where, e); } catch { /* ignore */ }
  }

  // The viewer jumped to t: skip queued audio well behind it. Audio near it stays, open piece
  // included, so the first line there has its context (the player sends on from t by itself).
  seek(t) {
    if (this._dead) return;
    this._skip = { seq: this._seq, t };
    const end = (q) => q.t + q.pcm.length / OUT_RATE;
    const openEnd = this._stream && this._pieceN ? this._mediaAt((this._stream.samples + this._pieceN) / OUT_RATE) : -Infinity;
    if (openEnd > t - CONTEXT_S || !this._queue.length) return;
    this._epoch++;
    const keep = this._queue.filter((q) => !q.pcm || end(q) > t - CONTEXT_S);
    while (keep.length && !keep[0].pcm && keep[1] && !keep[1].pcm) keep.shift();
    if (keep.length && keep[0].pcm) keep.unshift({ t: keep[0].t, pcm: null });
    this._queue = keep;
    this._queuedS = keep.reduce((n, q) => n + (q.pcm ? q.pcm.length / OUT_RATE : 0), 0);
    this._stream = null;
    this._piece = [];
    this._pieceN = 0;
    this._draftN = 0;
    this._kick();
  }

  // The page jumped or changed video: drop everything queued.
  reset() {
    this._epoch++;
    this._resets++;
    this._queue = [];
    this._queuedS = 0;
    this._expect = null;
    this._resampler = null;
    this._stream = null;
    this._piece = [];
    this._pieceN = 0;
    this._draftN = 0;
    this._draftSegs = null;
    clearTimeout(this._timer);
    try { this._decoder?.close(); } catch { /* ignore */ }
    this._decoder = null;
    this._decoderKey = '';
    this._lastIn = null;
  }

  async destroy() {
    this._dead = true;
    this.reset();
    const side = this._side;
    this._side = null;
    if (side) await side.destroy().catch(() => {});
  }
}
