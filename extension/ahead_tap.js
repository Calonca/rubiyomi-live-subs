/**
 * ahead_tap.js — content script (isolated world), with ahead_hook.js in the page's world.
 *
 * Receives copies of what the site's player appends to its Media Source buffers, keeps the
 * audio, splits it into encoded frames with their media time (WebM/Opus and fragmented
 * MP4/AAC) and sends them to the engine worker, which transcribes them ahead of playback
 * (ahead.js). Video buffers are told to the hook to stop copying.
 *
 * An MP4 buffer is used only once its init segment (moov) has been seen: without it the
 * time scale and the AAC config are unknown. A WebM buffer needs no init: Opus is always
 * 48 kHz and the default time scale is used unless the init says otherwise.
 *
 * Videos with copy protection get no look-ahead: at the first sign of it, everything made from the
 * sound so far is dropped here, in ahead_file.js, in the engine worker and in subs_cache.js.
 */
(() => {
  if (window.__rubiyomiAheadTap) return;

  const SEND_MS = 400;
  const MAX_BATCH = 120;

  // ---- small readers -----------------------------------------------------------------

  const u32 = (b, p) => ((b[p] << 24) >>> 0) + (b[p + 1] << 16) + (b[p + 2] << 8) + b[p + 3];
  const u64 = (b, p) => u32(b, p) * 4294967296 + u32(b, p + 4);
  const fourcc = (b, p) => String.fromCharCode(b[p], b[p + 1], b[p + 2], b[p + 3]);
  const toB64 = (u8) => {
    let s = '';
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  };
  const concat = (a, b) => {
    if (!a.length) return b;
    const out = new Uint8Array(a.length + b.length);
    out.set(a, 0);
    out.set(b, a.length);
    return out;
  };

  // EBML variable-length integer: { len, value } (value keeps the marker bit for ids).
  function vint(b, p, keepMarker) {
    if (p >= b.length) return null;
    const first = b[p];
    let len = 1;
    while (len <= 8 && !(first & (0x80 >> (len - 1)))) len++;
    if (len > 8 || p + len > b.length) return len > 8 ? { len: 0 } : null;
    let value = keepMarker ? first : first & (0xff >> len);
    let allOnes = value === (0xff >> len);
    for (let i = 1; i < len; i++) {
      value = value * 256 + b[p + i];
      if (b[p + i] !== 0xff) allOnes = false;
    }
    return { len, value, unknown: !keepMarker && allOnes };
  }

  // ---- WebM ----------------------------------------------------------------------------

  const EB = {
    EBML: 0x1a45dfa3, SEGMENT: 0x18538067, CLUSTER: 0x1f43b675, TRACKS: 0x1654ae6b, TRACKENTRY: 0xae,
    AUDIO: 0xe1, INFO: 0x1549a966, BLOCKGROUP: 0xa0, TIMECODESCALE: 0x2ad7b1, TIMECODE: 0xe7,
    SIMPLEBLOCK: 0xa3, BLOCK: 0xa1, TRACKNUMBER: 0xd7, TRACKTYPE: 0x83, CODECID: 0x86,
    CODECPRIVATE: 0x63a2, SAMPLINGFREQ: 0xb5, CHANNELS: 0x9f,
  };
  const EB_CONTAINERS = new Set([EB.SEGMENT, EB.CLUSTER, EB.TRACKS, EB.TRACKENTRY, EB.AUDIO, EB.INFO, EB.BLOCKGROUP]);
  const EB_SYNC = [[0x1f, 0x43, 0xb6, 0x75], [0x1a, 0x45, 0xdf, 0xa3], [0x18, 0x53, 0x80, 0x67]];

  class WebmDemux {
    constructor() {
      this.buf = new Uint8Array(0);
      this.synced = false;
      this.scale = 1e6; // ns per timecode tick
      this.clusterTc = null;
      this.tracks = {};
      this.cur = null;
    }

    cut() {
      this.buf = new Uint8Array(0);
      this.synced = false;
      this.clusterTc = null;
    }

    push(bytes, onFrame) {
      let b = concat(this.buf, bytes);
      let p = 0;
      for (;;) {
        if (!this.synced) {
          let at = -1;
          for (let i = p; i + 4 <= b.length && at < 0; i++) {
            for (const m of EB_SYNC) if (b[i] === m[0] && b[i + 1] === m[1] && b[i + 2] === m[2] && b[i + 3] === m[3]) { at = i; break; }
          }
          if (at < 0) { p = Math.max(p, b.length - 3); break; }
          p = at;
          this.synced = true;
        }
        const id = vint(b, p, true);
        if (!id) break;
        if (!id.len) { this.synced = false; p++; continue; }
        const size = vint(b, p + id.len, false);
        if (!size) break;
        if (!size.len) { this.synced = false; p++; continue; }
        const head = id.len + size.len;
        if (EB_CONTAINERS.has(id.value)) {
          if (id.value === EB.TRACKENTRY) this.cur = {};
          if (id.value === EB.CLUSTER) this.clusterTc = null;
          p += head;
          continue;
        }
        if (size.unknown || size.value > 64 * 1024 * 1024) { this.synced = false; p++; continue; }
        if (p + head + size.value > b.length) break; // wait for the rest
        this._leaf(id.value, b.subarray(p + head, p + head + size.value), onFrame);
        p += head + size.value;
      }
      this.buf = b.subarray(p).slice();
    }

    _leaf(id, d, onFrame) {
      const uint = () => { let v = 0; for (const x of d) v = v * 256 + x; return v; };
      switch (id) {
        case EB.TIMECODESCALE: this.scale = uint() || 1e6; break;
        case EB.TIMECODE: this.clusterTc = uint(); break;
        case EB.TRACKNUMBER: if (this.cur) this.tracks[uint()] = this.cur; break;
        case EB.TRACKTYPE: if (this.cur) this.cur.type = uint(); break;
        case EB.CODECID: if (this.cur) this.cur.codec = String.fromCharCode(...d); break;
        case EB.CODECPRIVATE: if (this.cur) this.cur.priv = d.slice(); break;
        case EB.CHANNELS: if (this.cur) this.cur.channels = uint(); break;
        case EB.SAMPLINGFREQ: if (this.cur) {
          const v = new DataView(d.buffer, d.byteOffset, d.byteLength);
          this.cur.rate = d.length === 4 ? v.getFloat32(0) : v.getFloat64(0);
        } break;
        case EB.SIMPLEBLOCK:
        case EB.BLOCK: {
          if (this.clusterTc == null) break;
          const tn = vint(d, 0, false);
          if (!tn || !tn.len || d.length < tn.len + 3) break;
          const rel = (d[tn.len] << 8 | d[tn.len + 1]) << 16 >> 16;
          const flags = d[tn.len + 2];
          if ((flags >> 1) & 3) break; // laced blocks: not used for Opus in WebM
          const t = ((this.clusterTc + rel) * this.scale) / 1e9;
          onFrame({ track: tn.value, t, data: d.subarray(tn.len + 3).slice() });
          break;
        }
        default:
      }
    }
  }

  // ---- fragmented MP4 ------------------------------------------------------------------

  function* boxes(b, start, end) {
    let p = start;
    while (p + 8 <= end) {
      let size = u32(b, p);
      const type = fourcc(b, p + 4);
      let head = 8;
      if (size === 1) { size = u64(b, p + 8); head = 16; } else if (size === 0) size = end - p;
      if (size < head || p + size > end) return;
      yield { type, start: p, body: p + head, end: p + size };
      p += size;
    }
  }
  const child = (b, box, type) => { for (const c of boxes(b, box.body, box.end)) if (c.type === type) return c; return null; };

  function parseMoov(b, moov) {
    for (const trak of boxes(b, moov.body, moov.end)) {
      if (trak.type !== 'trak') continue;
      const mdia = child(b, trak, 'mdia');
      const hdlr = mdia && child(b, mdia, 'hdlr');
      if (!hdlr || fourcc(b, hdlr.body + 8) !== 'soun') continue;
      const tkhd = child(b, trak, 'tkhd');
      const trackId = tkhd ? u32(b, tkhd.body + (b[tkhd.body] === 1 ? 20 : 12)) : 1;
      const mdhd = child(b, mdia, 'mdhd');
      const timescale = mdhd ? u32(b, mdhd.body + (b[mdhd.body] === 1 ? 20 : 12)) : 0;
      const stbl = child(b, child(b, mdia, 'minf') || mdia, 'stbl');
      const stsd = stbl && child(b, stbl, 'stsd');
      if (!stsd) continue;
      // stsd: full box (4) + entry count (4), then sample entries.
      for (const entry of boxes(b, stsd.body + 8, stsd.end)) {
        const channels = (b[entry.body + 16] << 8) | b[entry.body + 17];
        const rate = u32(b, entry.body + 24) >>> 16;
        if (entry.type === 'mp4a') {
          const esds = [...boxes(b, entry.body + 28, entry.end)].find((x) => x.type === 'esds');
          const asc = esds && findAsc(b, esds.body + 4, esds.end);
          if (asc) return { trackId, timescale, codec: 'aac', channels, sampleRate: rate, description: asc };
        } else if (entry.type === 'Opus') {
          return { trackId, timescale, codec: 'opus', channels, sampleRate: 48000, description: null };
        }
      }
    }
    return null;
  }

  // The AAC AudioSpecificConfig: descriptor tag 5 inside the ES descriptor.
  function findAsc(b, p, end) {
    const len = (q) => { let n = 0; let k = 0; for (; k < 4; k++) { n = (n << 7) | (b[q + k] & 0x7f); if (!(b[q + k] & 0x80)) break; } return [n, k + 1]; };
    while (p < end) {
      const tag = b[p];
      const [n, l] = len(p + 1);
      const body = p + 1 + l;
      if (tag === 0x05) return b.slice(body, body + n);
      if (tag === 0x03) { let q = body + 3; const f = b[body + 2]; if (f & 0x80) q += 2; if (f & 0x40) q += 1 + b[q]; if (f & 0x20) q += 2; p = q; continue; }
      if (tag === 0x04) { p = body + 13; continue; }
      p = body + n;
    }
    return null;
  }

  class Mp4Demux {
    constructor() {
      this.buf = new Uint8Array(0);
      this.track = null;      // from moov
      this.pending = null;    // samples of the last moof: [{ t, abs, size }]
      this.abs = 0;           // stream offset of buf[0]
      this.durations = [];    // seen without a moov, to tell audio from video
    }

    cut() {
      this.buf = new Uint8Array(0);
      this.pending = null;
      this.abs = 0;
    }

    push(bytes, onFrame, onInit) {
      const b = concat(this.buf, bytes);
      let p = 0;
      while (p + 8 <= b.length) {
        let size = u32(b, p);
        const type = fourcc(b, p + 4);
        if (!/^[a-z0-9 ]{4}$/i.test(type)) { p++; continue; } // lost: look for the next box
        if (size === 1) { if (p + 16 > b.length) break; size = u64(b, p + 8); }
        if (size < 8) { p++; continue; }
        if (p + size > b.length) break;
        const box = { type, start: p, body: p + (u32(b, p) === 1 ? 16 : 8), end: p + size };
        if (type === 'moov') {
          this.track = parseMoov(b, box);
          onInit(this.track);
        } else if (type === 'moof') {
          this._moof(b, box);
        } else if (type === 'mdat' && this.pending) {
          const mdatAbs = this.abs + box.body;
          for (const s of this.pending) {
            const at = s.abs - mdatAbs;
            if (at >= 0 && at + s.size <= box.end - box.body) onFrame({ t: s.t, data: b.slice(box.body + at, box.body + at + s.size) });
          }
          this.pending = null;
        }
        p += size;
      }
      this.abs += p;
      this.buf = b.subarray(p).slice();
    }

    _moof(b, moof) {
      const samples = [];
      for (const traf of boxes(b, moof.body, moof.end)) {
        if (traf.type !== 'traf') continue;
        const tfhd = child(b, traf, 'tfhd');
        if (!tfhd) continue;
        const flags = u32(b, tfhd.body) & 0xffffff;
        const trackId = u32(b, tfhd.body + 4);
        let q = tfhd.body + 8;
        let base = this.abs + moof.start;
        if (flags & 0x1) { base = u64(b, q); q += 8; }
        if (flags & 0x2) q += 4;
        let defDur = 0;
        let defSize = 0;
        if (flags & 0x8) { defDur = u32(b, q); q += 4; }
        if (flags & 0x10) { defSize = u32(b, q); q += 4; }
        const tfdt = child(b, traf, 'tfdt');
        let time = tfdt ? (b[tfdt.body] === 1 ? u64(b, tfdt.body + 4) : u32(b, tfdt.body + 4)) : 0;
        for (const trun of boxes(b, traf.body, traf.end)) {
          if (trun.type !== 'trun') continue;
          const tf = u32(b, trun.body) & 0xffffff;
          const n = u32(b, trun.body + 4);
          let r = trun.body + 8;
          let off = base;
          if (tf & 0x1) { off = base + (u32(b, r) | 0); r += 4; }
          if (tf & 0x4) r += 4;
          for (let i = 0; i < n; i++) {
            let dur = defDur;
            let size = defSize;
            if (tf & 0x100) { dur = u32(b, r); r += 4; }
            if (tf & 0x200) { size = u32(b, r); r += 4; }
            if (tf & 0x400) r += 4;
            if (tf & 0x800) r += 4;
            if (!this.track) this.durations.push(dur);
            if (this.track && (trackId === this.track.trackId || !this.track.trackId) && this.track.timescale) {
              samples.push({ t: time / this.track.timescale, abs: off, size });
            }
            off += size;
            time += dur;
          }
        }
      }
      this.pending = samples;
    }
  }

  // ---- buffers ---------------------------------------------------------------------------

  const buffers = new Map(); // id -> { kind: 'unknown' | 'audio' | 'video', demux, info, probe }
  let batch = null;
  let timer = null;
  let enabled = true;
  let isProtected = false; // until the page is loaded again
  let hookAnswered = false; // the hook has said whether it saw copy protection before Start

  const ignore = (id) => window.postMessage({ __rubiyomiTapIgnore: id }, location.origin === 'null' ? '*' : location.origin);
  const send = (msg) => { try { chrome.runtime.sendMessage(msg).catch(() => {}); } catch { /* reloaded */ } };

  function discardBatch() {
    if (timer) { clearTimeout(timer); timer = null; }
    batch = null;
  }

  function protect() {
    if (isProtected) return;
    isProtected = true;
    buffers.clear();
    discardBatch();
    window.__rubiyomiAheadFile?.drop();
    send({ type: 'AHEAD_RESET' });
    window.__rubiyomiSubs?.aheadRefuse();
    window.postMessage({ __rubiyomiTapProtected: true }, location.origin === 'null' ? '*' : location.origin);
  }

  function flush() {
    timer = null;
    if (!batch || !batch.frames.length) return;
    const b = batch;
    batch = null;
    send({ type: 'AHEAD_AUDIO', codec: b.info.codec, sampleRate: b.info.sampleRate, channels: b.info.channels, description: b.info.description ? toB64(b.info.description) : null, frames: b.frames });
  }

  function emit(info, t) {
    return (f) => {
      if (!enabled) return;
      const key = `${info.codec}|${info.sampleRate}|${info.channels}`;
      if (batch && batch.key !== key) flush();
      if (!batch) batch = { key, info, frames: [] };
      batch.frames.push([Number((f.t + t.offset).toFixed(6)), toB64(f.data)]);
      if (batch.frames.length >= MAX_BATCH) flush();
      else if (!timer) timer = setTimeout(flush, SEND_MS);
    };
  }

  function kindFromMime(mime) {
    const m = String(mime || '').toLowerCase();
    if (!m) return { kind: 'unknown' };
    if (m.startsWith('video/')) return { kind: 'video' };
    return { kind: 'audio', container: m.includes('webm') ? 'webm' : 'mp4' };
  }

  function bufferFor(id, mime) {
    let st = buffers.get(id);
    if (!st) {
      st = { ...kindFromMime(mime), probe: [], offset: 0 };
      buffers.set(id, st);
      if (st.kind === 'video') ignore(id);
    }
    return st;
  }

  function onData(m) {
    const st = bufferFor(m.id, m.mime);
    if (st.kind === 'video') return;
    st.offset = Number(m.offset) || 0;
    const bytes = m.bytes instanceof Uint8Array ? m.bytes : new Uint8Array(m.bytes);
    let input = bytes;
    if (!st.container) {
      // No MIME (the buffer was made before the hook, maybe mid-stream): look for a WebM
      // cluster or EBML header, or for MP4 boxes, in what came so far.
      st.sniff = concat(st.sniff || new Uint8Array(0), bytes);
      st.container = sniffContainer(st.sniff);
      if (!st.container) {
        if (st.sniff.length > 4 * 1024 * 1024) { st.kind = 'video'; ignore(m.id); }
        return;
      }
      input = st.sniff;
      st.sniff = null;
    }
    if (!st.demux) st.demux = st.container === 'webm' ? new WebmDemux() : new Mp4Demux();

    if (st.container === 'webm') {
      st.demux.push(input, (f) => {
        const tr = st.demux.tracks[f.track];
        if (st.kind === 'unknown') {
          if (tr && tr.codec) {
            st.kind = tr.codec.startsWith('A_') ? 'audio' : 'video';
          } else {
            st.probe.push(f);
            if (st.probe.length < 12) return;
            // Opus frames: 20 ms apart and small; video frames are neither.
            const gaps = st.probe.slice(1).map((x, i) => Math.round((x.t - st.probe[i].t) * 1000));
            const opus = gaps.filter((g) => g === 20).length >= gaps.length - 2 && st.probe.every((x) => x.data.length < 2000);
            st.kind = opus ? 'audio' : 'video';
          }
          if (st.kind === 'video') { ignore(m.id); return; }
          const probe = st.probe;
          st.probe = [];
          for (const p of probe) emitWebm(st, p);
        }
        if (st.kind !== 'audio') return;
        emitWebm(st, f);
      });
      if (st.kind === 'video') ignore(m.id);
    } else {
      st.demux.push(input, (f) => st.emit && st.emit(f), (track) => {
        if (!track) { st.kind = 'video'; ignore(m.id); return; }
        st.kind = 'audio';
        const info = { codec: track.codec, sampleRate: track.sampleRate, channels: track.channels, description: track.description };
        // Players may send the same init (moov) again with every segment: only a different
        // stream starts look-ahead over.
        const same = st.info && ['codec', 'sampleRate', 'channels', 'description'].every((k) => String(st.info[k] ?? '') === String(info[k] ?? ''));
        if (same && st.emit) return;
        st.info = info;
        st.emit = emit(st.info, st);
        discardBatch();
        send({ type: 'AHEAD_RESET' });
      });
      if (!st.demux.track && st.kind === 'unknown' && st.demux.durations.length >= 4) {
        // No init seen: AAC frames last 1024 samples; anything else is video.
        if (!st.demux.durations.every((d) => d === 1024 || d === 960)) { st.kind = 'video'; ignore(m.id); }
      }
    }
  }

  function sniffContainer(b) {
    for (let i = 0; i + 8 <= b.length; i++) {
      const x = b[i];
      if ((x === 0x1f && b[i + 1] === 0x43 && b[i + 2] === 0xb6 && b[i + 3] === 0x75)
        || (x === 0x1a && b[i + 1] === 0x45 && b[i + 2] === 0xdf && b[i + 3] === 0xa3)) return 'webm';
      if (i >= 4 && x === 0x6d && b[i + 1] === 0x6f && (b[i + 2] === 0x6f) && (b[i + 3] === 0x66 || b[i + 3] === 0x76)) return 'mp4'; // moof, moov
      if (x === 0x6d && b[i + 1] === 0x64 && b[i + 2] === 0x61 && b[i + 3] === 0x74) return 'mp4'; // mdat
    }
    return null;
  }

  function emitWebm(st, f) {
    if (!st.emit) {
      const tr = st.demux.tracks[f.track] || {};
      if (tr.codec && tr.codec !== 'A_OPUS') { st.kind = 'video'; return; } // only Opus in WebM
      st.info = { codec: 'opus', sampleRate: 48000, channels: tr.channels || 2, description: tr.priv || null };
      st.emit = emit(st.info, st);
    }
    st.emit(f);
  }

  window.addEventListener('message', (ev) => {
    if (ev.source !== window || !ev.data || !ev.data.__rubiyomiTap) return;
    const m = ev.data.__rubiyomiTap;
    if (isProtected) return;
    try {
      if (m.kind === 'protected') {
        protect();
      } else if (m.kind === 'clear') {
        hookAnswered = true;
      } else if (m.kind === 'new') {
        buffers.delete(m.id);
        const st = bufferFor(m.id, m.mime);
        if (st.kind === 'audio') {
          discardBatch();
          send({ type: 'AHEAD_RESET' }); // a new video or a new stream
        }
      } else if (m.kind === 'data' && enabled) {
        onData(m);
      } else if (m.kind === 'abort') {
        // The player cut an append short (a seek): drop the partial bytes, keep what the
        // init segment said, find the next cluster or box.
        const st = buffers.get(m.id);
        if (st?.demux) st.demux.cut();
        if (st) st.sniff = null;
      }
    } catch { /* a stream we cannot read: it stays live */ }
  });

  // May what is heard come from a player of another origin that uses copy protection? The page has
  // to permit that, and more cannot be seen from here. A frame smaller than a video of the page
  // that plays with sound, such as an advertisement, does not count.
  function mayEmbedProtected() {
    let own = 0;
    let embedded = 0;
    const area = (el) => {
      const { width, height } = el.getBoundingClientRect();
      return width >= 50 && height >= 50 && el.checkVisibility({ visibilityProperty: true }) ? width * height : 0;
    };
    // The attribute counts too: Chrome's answer is about the address in `src`, and the frame may
    // have been sent on to another one.
    const permitted = (frame) => (frame.permissionsPolicy || frame.featurePolicy)?.allowsFeature('encrypted-media')
      || /(^|;)\s*encrypted-media(?!\s+'none')/i.test(frame.allow);
    const look = (doc) => {
      for (const v of doc.querySelectorAll('video, audio')) {
        window.__rubiyomiAheadTap.isProtected(v);
        if (!v.paused && !v.muted && v.volume > 0) own = Math.max(own, area(v));
      }
      for (const frame of doc.querySelectorAll('iframe')) {
        if (frame.contentDocument) look(frame.contentDocument); // of the same origin
        else if (permitted(frame)) embedded = Math.max(embedded, area(frame));
      }
    };
    look(document);
    return embedded > 0 && embedded >= own;
  }

  // words/service.js asks before it sends anything from the subtitles. 'maybe': a player in a frame
  // may be protected; null: not known yet.
  chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
    if (msg?.type !== 'COPY_PROTECTION') return;
    const embedded = mayEmbedProtected(); // finds keys as well
    reply({ isProtected: isProtected || (embedded ? 'maybe' : hookAnswered ? false : null) });
  });

  window.__rubiyomiAheadTap = {
    // Does the page, or this video of it, use copy protection?
    isProtected(video) {
      if (video?.mediaKeys) protect();
      return isProtected;
    },
    setEnabled(on) {
      enabled = Boolean(on);
      window.postMessage({ __rubiyomiTapOn: enabled }, location.origin === 'null' ? '*' : location.origin);
      if (!enabled) { batch = null; buffers.clear(); }
    },
    // For tests.
    state() {
      return [...buffers.entries()].map(([id, st]) => ({ id, kind: st.kind, container: st.container || null, info: st.info ? { ...st.info, description: st.info.description ? st.info.description.length : 0 } : null }));
    },
  };
})();
