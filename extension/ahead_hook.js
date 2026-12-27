/**
 * ahead_hook.js — runs in the page's own (MAIN) world, from document start on YouTube
 * (registered by background.js), or injected at Start on other sites and on tabs opened before that.
 *
 * Copies what the site's player appends to its Media Source buffers, so ahead_tap.js (the
 * extension's side of the page) can transcribe the audio the player has downloaded ahead of
 * playback. Works for any player that streams through MSE without DRM (YouTube, hls.js,
 * dash.js, shaka...).
 *
 * Until captions start it is dormant: it posts nothing and only keeps, for audio buffers, the
 * init segment and the most recent appends (a few MB), so that look-ahead can start at once
 * from what the player had already buffered. Video buffers are never kept.
 *
 * Once a video of the page uses copy protection (Encrypted Media Extensions), what was kept is
 * dropped and nothing is copied any more, until the page is loaded again.
 */
(() => {
  if (window.__rubiyomiAheadHook) return;
  window.__rubiyomiAheadHook = true;

  const TAG = '__rubiyomiTap';
  const INIT_MAX = 64 * 1024;       // the init segment: first appends of a buffer
  const RING_MAX = 3 * 1024 * 1024; // recent appends kept per audio buffer while dormant
  const ids = new WeakMap();
  const state = new Map();          // id -> { mime, init: [], initBytes, ring: [], ringBytes, offset }
  const ignored = new Set();
  let nextId = 1;
  let lastAudioId = null;
  let on = false;
  let isProtected = false;

  const idOf = (sb) => {
    let id = ids.get(sb);
    if (!id) { id = nextId++; ids.set(sb, id); }
    return id;
  };
  const target = location.origin === 'null' ? '*' : location.origin;
  const post = (m, transfer) => {
    try { window.postMessage({ [TAG]: m }, target, transfer || []); } catch { /* ignore */ }
  };
  const isVideo = (mime) => /^video\//i.test(mime || '');

  function stateOf(id, mime) {
    let st = state.get(id);
    if (!st) {
      st = { mime: mime || '', init: [], initBytes: 0, ring: [], ringBytes: 0, offset: 0, broken: false };
      state.set(id, st);
    }
    return st;
  }

  function protect() {
    isProtected = true;
    state.clear();
    post({ kind: 'protected' });
  }

  // The signs of copy protection. They count for the sound too when only the picture is
  // encrypted. Asking which key systems there are is not a sign: pages without protected videos
  // do it as well. The keys themselves are only passed on.
  window.addEventListener('encrypted', protect, true);
  const media = window.HTMLMediaElement.prototype;
  const setMediaKeys = media.setMediaKeys;
  if (setMediaKeys) {
    media.setMediaKeys = function (keys) {
      if (keys) protect();
      return setMediaKeys.apply(this, arguments);
    };
  }
  if ([...document.querySelectorAll('video, audio')].some((v) => v.mediaKeys)) protect();

  function keep(st, bytes, offset) {
    st.offset = offset;
    if (st.initBytes < INIT_MAX && !st.ring.length) {
      st.init.push(bytes);
      st.initBytes += bytes.length;
      return;
    }
    st.ring.push(bytes);
    st.ringBytes += bytes.length;
    while (st.ringBytes > RING_MAX && st.ring.length > 1) {
      st.ringBytes -= st.ring.shift().length;
      st.broken = true; // the ring no longer follows on from the init segment
    }
  }

  // Captions started: hand over what was kept for the active audio buffer (ignoring stale
  // buffers from ads or earlier audio tracks), then copy every append as it happens.
  function replay() {
    const entries = lastAudioId != null && state.has(lastAudioId) && !ignored.has(lastAudioId)
      ? [[lastAudioId, state.get(lastAudioId)]]
      : [...state.entries()];
    for (const [id, st] of entries) {
      if (isVideo(st.mime) || ignored.has(id)) continue;
      post({ kind: 'new', id, mime: st.mime });
      for (const b of st.init) post({ kind: 'data', id, mime: st.mime, offset: st.offset, bytes: b.slice() });
      if (st.ring.length) {
        if (st.broken) post({ kind: 'abort', id }); // the ring does not follow on from the init segment
        for (const b of st.ring) post({ kind: 'data', id, mime: st.mime, offset: st.offset, bytes: b.slice() });
      }
    }
  }

  for (const MS of [window.MediaSource, window.ManagedMediaSource].filter(Boolean)) {
    const add = MS.prototype.addSourceBuffer;
    MS.prototype.addSourceBuffer = function addSourceBuffer(mime) {
      const sb = add.call(this, mime);
      if (isProtected) return sb;
      try {
        const id = idOf(sb);
        state.delete(id);
        stateOf(id, String(mime));
        if (!isVideo(String(mime))) lastAudioId = id;
        if (on) post({ kind: 'new', id, mime: String(mime) });
      } catch { /* ignore */ }
      return sb;
    };
  }

  for (const SB of [window.SourceBuffer, window.ManagedSourceBuffer].filter(Boolean)) {
    const append = SB.prototype.appendBuffer;
    SB.prototype.appendBuffer = function appendBuffer(data) {
      if (isProtected) return append.call(this, data);
      try {
        const id = idOf(this);
        const st = stateOf(id);
        if (!ignored.has(id) && !isVideo(st.mime)) {
          const view = data instanceof ArrayBuffer
            ? new Uint8Array(data)
            : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
          const bytes = view.slice();
          const offset = this.timestampOffset || 0;
          // Kept only when the MIME says audio (the hook was there when the buffer was made).
          if (st.mime) {
            lastAudioId = id;
            keep(st, bytes, offset);
          }
          if (on) {
            const copy = st.mime ? bytes.slice() : bytes;
            post({ kind: 'data', id, mime: st.mime, offset, bytes: copy }, [copy.buffer]);
          }
        }
      } catch { /* never break the player */ }
      return append.call(this, data);
    };

    // A seek: the player drops what it was appending and starts again elsewhere.
    // (remove() is not one: players call it all the time to drop what was played.)
    const abort = SB.prototype.abort;
    if (abort) {
      SB.prototype.abort = function (...args) {
        try {
          const id = idOf(this);
          const st = state.get(id);
          if (st) { st.ring = []; st.ringBytes = 0; st.broken = true; }
          if (on && !ignored.has(id)) post({ kind: 'abort', id });
        } catch { /* ignore */ }
        return abort.apply(this, args);
      };
    }

    const changeType = SB.prototype.changeType;
    if (changeType) {
      SB.prototype.changeType = function (mime) {
        if (isProtected) return changeType.call(this, mime);
        try {
          const id = idOf(this);
          state.delete(id);
          stateOf(id, String(mime));
          ignored.delete(id);
          if (!isVideo(String(mime))) lastAudioId = id;
          if (on) post({ kind: 'new', id, mime: String(mime) });
        } catch { /* ignore */ }
        return changeType.call(this, mime);
      };
    }
  }

  window.addEventListener('message', (ev) => {
    if (ev.source !== window || !ev.data) return;
    if (typeof ev.data.__rubiyomiTapIgnore === 'number') {
      ignored.add(ev.data.__rubiyomiTapIgnore);
      state.delete(ev.data.__rubiyomiTapIgnore);
      if (lastAudioId === ev.data.__rubiyomiTapIgnore) lastAudioId = null;
    }
    if (ev.data.__rubiyomiTapProtected && !isProtected) protect();
    if (typeof ev.data.__rubiyomiTapOn === 'boolean') {
      const was = on;
      on = ev.data.__rubiyomiTapOn;
      if (on) post({ kind: isProtected ? 'protected' : 'clear' });
      if (on && !was && !isProtected) replay();
    }
  });
})();
