/**
 * ahead_file.js — content script: look-ahead for plain video files (<video src="…mp4/webm">).
 *
 * Sites that stream through Media Source are tapped by ahead_hook.js/ahead_tap.js. A plain
 * file instead gets a hidden second <video> of the same file, played ahead of the visible one
 * at 3x with pitch correction off: its sound is then exactly the original sped up, so
 * resampling it back gives the original audio (3x keeps everything up to 8 kHz, all 16 kHz
 * speech recognition needs). It is read through Web Audio (never sent to the speakers),
 * resampled to 16 kHz here and sent to the engine worker with its media time.
 *
 * Needs the file to be readable by the page: same origin, or served with CORS. Otherwise the
 * browser hands Web Audio only silence and captions stay live. A video with copy protection is not
 * read a second time (ahead_tap.js).
 */
(() => {
  if (window.__rubiyomiAheadFile) return;

  const RATE = 3;
  const LEAD_MAX_S = 300;     // stop this far ahead of playback
  const LEAD_RESUME_S = 240;
  const SEND_S = 1;           // media seconds per message
  const OUT_RATE = 16000;

  // Same resampler as ahead.js (content scripts cannot import modules).
  class Resampler {
    constructor(inRate) {
      this.inRate = inRate;
      this.step = inRate / OUT_RATE;
      this.cut = Math.min(1, OUT_RATE / inRate) * 0.92;
      this.half = Math.ceil(8 / this.cut);
      this.buf = new Float32Array(this.half);
      this.pos = this.half;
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
        let acc = 0;
        let norm = 0;
        for (let k = -H; k <= H; k++) {
          const d = (k - frac) * cut;
          const w = 0.5 + 0.5 * Math.cos((Math.PI * (k - frac)) / (H + 1));
          const h = (d === 0 ? 1 : Math.sin(Math.PI * d) / (Math.PI * d)) * w;
          acc += buf[c + k] * h;
          norm += h;
        }
        out.push(acc / norm);
        this.pos += this.step;
      }
      const keepFrom = Math.max(0, Math.floor(this.pos) - H - 1);
      this.buf = buf.subarray(keepFrom).slice();
      this.pos -= keepFrom;
      return Float32Array.from(out);
    }
  }

  let enabled = true;
  let url = null;
  let hv = null;          // the hidden player
  let ctx = null;
  let node = null;
  let res = null;
  let anchor = null;      // { t: media time of the resampler's first output, n: outputs so far }
  let off = -Infinity;    // seconds the count of samples is from the player's clock, in this message
  let pending = [];
  let pendingT = null;
  let pendingN = 0;
  let failed = new Set(); // files this page cannot read

  const ctl = () => window.__rubiyomiCaptions;
  const send = (msg) => { try { chrome.runtime.sendMessage(msg).catch(() => {}); } catch { /* reloaded */ } };

  function toB64Int16(chunks, n) {
    const out = new Int16Array(n);
    let o = 0;
    for (const c of chunks) for (let i = 0; i < c.length; i++) out[o++] = Math.max(-32768, Math.min(32767, Math.round(c[i] * 32767)));
    const u8 = new Uint8Array(out.buffer);
    let s = '';
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  }

  function flush() {
    if (pendingN && pendingT != null) send({ type: 'AHEAD_PCM', t: pendingT - off, pcm: toB64Int16(pending, pendingN) });
    if (anchor && pendingN) anchor.t -= off;
    off = -Infinity;
    pending = [];
    pendingN = 0;
    pendingT = null;
  }

  function drop() {
    pending = [];
    pendingN = 0;
    stop();
  }

  function stop() {
    flush();
    if (hv) { try { hv.pause(); hv.removeAttribute('src'); hv.load(); hv.remove(); } catch { /* ignore */ } }
    if (ctx) ctx.close().catch(() => {});
    hv = null;
    ctx = null;
    node = null;
    url = null;
    res = null;
    anchor = null;
  }

  function onAudio(e) {
    if (!hv || hv.paused || hv.seeking || hv.readyState < 3) { anchor = null; return; }
    const ib = e.inputBuffer;
    const n = ib.length;
    const x = new Float32Array(n);
    for (let c = 0; c < ib.numberOfChannels; c++) {
      const d = ib.getChannelData(c);
      for (let i = 0; i < n; i++) x[i] += d[i] / ib.numberOfChannels;
    }
    // At 3x, one real second holds three media seconds: samples per media second = rate / 3.
    const inRate = ctx.sampleRate / hv.playbackRate;
    const now = hv.currentTime;
    // Where this block sits in the media: by count since the anchor, re-anchored on a stall.
    if (!anchor || !res || res.inRate !== inRate || Math.abs(anchor.t + (anchor.in + n) / inRate - now) > 0.35) {
      flush();
      res = new Resampler(inRate);
      anchor = { t: now - n / inRate, in: 0, n: 0 };
    }
    anchor.in += n;
    // Chrome loses some samples when it is late, most often without a sound card, and the count falls
    // behind. A late call makes one block look further behind than it is: the largest value is right.
    off = Math.max(off, anchor.t + anchor.in / inRate - now);
    const y = res.push(x);
    if (!y.length) return;
    if (pendingT == null) pendingT = anchor.t + anchor.n / OUT_RATE;
    anchor.n += y.length;
    pending.push(y);
    pendingN += y.length;
    if (pendingN >= SEND_S * OUT_RATE) flush();
  }

  async function start(src, v) {
    stop();
    url = src;
    hv = document.createElement('video');
    if (new URL(src, location.href).origin !== location.origin) hv.crossOrigin = 'anonymous';
    hv.preload = 'auto';
    hv.muted = false;            // muted would feed Web Audio silence; it is never wired to the speakers
    hv.preservesPitch = false;
    hv.playsInline = true;
    hv.style.cssText = 'position:fixed;left:-10px;top:-10px;width:1px;height:1px;opacity:0;pointer-events:none';
    hv.addEventListener('error', () => { failed.add(src); stop(); }, { once: true });
    hv.src = src;
    document.documentElement.append(hv);
    ctx = new AudioContext();
    const source = ctx.createMediaElementSource(hv);
    node = ctx.createScriptProcessor(1024, 2, 1);
    node.onaudioprocess = onAudio;
    source.connect(node);
    node.connect(ctx.destination); // it writes nothing: silence
    hv.currentTime = Math.max(0, v.currentTime + 0.5);
    hv.playbackRate = RATE;
    try {
      await ctx.resume();
      await hv.play();
    } catch {
      failed.add(src);
      stop();
    }
  }

  function tick() {
    const c = ctl();
    const v = c?._observedVideo || document.querySelector('video');
    if (!enabled || !c?.visible || !v || window.__rubiyomiAheadTap.isProtected(v)) { if (hv) stop(); return; }
    const src = v.currentSrc || '';
    // Media Source players (blob:) are handled by the buffer tap; live streams have no future.
    if (!/^https?:/.test(src) || !Number.isFinite(v.duration) || failed.has(src)) { if (hv) stop(); return; }
    if (src !== url) { start(src, v); return; }
    if (!hv) return;
    const lead = hv.currentTime - v.currentTime;
    if (lead < -0.5 || lead > LEAD_MAX_S + 60) {
      // The viewer jumped past it, or far back: start again just ahead of them.
      anchor = null;
      hv.currentTime = Math.min(v.duration, v.currentTime + 0.5);
    }
    if (!hv.paused && lead > LEAD_MAX_S) hv.pause();
    else if (hv.paused && !hv.ended && lead < LEAD_RESUME_S) hv.play().catch(() => {});
    if (hv.playbackRate !== RATE) hv.playbackRate = RATE;
  }

  setInterval(tick, 500);

  window.__rubiyomiAheadFile = {
    setEnabled(on) { enabled = Boolean(on); if (!enabled) stop(); },
    drop,
    // For tests.
    state() { return hv ? { url, t: hv.currentTime, rate: hv.playbackRate, paused: hv.paused } : null; },
  };
})();
