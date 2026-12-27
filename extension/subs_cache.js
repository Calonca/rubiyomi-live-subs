/**
 * subs_cache.js — subtitle cache keyed on video time (content script, before content.js).
 *
 * Every finished line is stored with its start and end in video time (video.currentTime),
 * per video: YouTube by video id, other sites by page URL + duration, both per language.
 * Video time comes from a running record of (wall clock, currentTime, rate, paused) samples;
 * the engine worker stamps each line with the wall clock of its audio.
 *
 * The parts of the video that were heard are "covered". Playing inside a covered part shows
 * the stored lines in step with currentTime and holds recognition; past its end recognition
 * resumes. A seek drops the line in progress (its audio is mixed). When only the length of the video
 * changes, as streaming players do while they load, it is still the same video.
 *
 * Memory only: the cache lives as long as this tab's page and is gone when the tab closes or
 * the extension reloads. Live streams (no finite duration) are not cached.
 */
(() => {
  if (window.__rubiyomiSubs) return;

  const TICK_MS = 100;
  const MAX_SAMPLES = 3000;  // 5 minutes of video-time samples
  const MAX_VIDEOS = 20;
  const MAX_LINES = 4000;    // per video
  const LINGER_S = 3;        // a line stays eligible this long after its end
  const MIN_RUN_S = 0.5;
  const MERGE_GAP_S = 0.3;   // covered stretches this close count as one
  const ENTER_LEAD_S = 2.0;  // continuous playback needs this much look-ahead lead before leaving live
  const PREWARM_LEAD_S = 2.0; // wake live silently this long before covered audio runs out
  const EDGE_FRESH_MS = 3000; // look-ahead sent something this recently ...
  const EDGE_GAP_S = 1.0;     // ... and heard up to this close behind the viewer:
  const EDGE_HOLD_MS = 450;   // hold only briefly on empty screen (last line stays visible during HOLD_S)
  const HOLD_S = 0.45;       // a synced line stays this long past its end (time to read; the next line's start cuts it)
  const AHEAD_STALE_MS = 60000; // of playing without news from look-ahead: it no longer runs
  const SOURCE_HOLD_MS = 1000; // the bar names another source once it has held this long

  const videos = new Map(); // key -> { lines: [{ s, e, t }], covered: [[s, e]] }

  let lang = 'ja';
  try {
    chrome.storage?.local.get('asrConfig').then((r) => { lang = r?.asrConfig?.lang || 'ja'; }).catch(() => {});
    chrome.storage?.onChanged.addListener((ch, area) => {
      if (area === 'local' && ch.asrConfig) lang = ch.asrConfig.newValue?.lang || 'ja';
    });
  } catch { /* no storage: keep ja */ }

  let video = null;
  let key = null;
  let entry = null;
  let playing = null;     // { src, page } the key was made for
  let samples = [];
  let gen = 0;            // bumps on every seek or video change
  let mode = 'live';      // 'live' | 'replay'
  let run = null;         // { s, e, gen }: the part heard since recognition (re)started
  let needReset = false;  // a seek happened; tell the engine on the next tick
  let uttWall = null;     // fallback start of the line in progress (engines without timings)
  let shown = -1;         // index of the cached line on screen
  let findTicks = 0;
  let ahead = null;       // a look-ahead source is running: { source, at, idle: ms played since }
  let refused = false;    // the page uses copy protection: no look-ahead
  let source = 'live';    // what the bar says the lines come from: 'live' | 'ahead' | 'cache'
  let sourceNext = null;  // { name, since }: another source, not yet held long enough
  let syncedText = null;  // the synced line on screen (null: none drawn by the cache)
  let handoffKeep = false; // keep the last live line visible until the first synced line appears
  let livePrewarmed = false; // live silently un-held near the end of covered so Replay->Live has zero gap
  let prewarmLiveMsg = null; // latest live SUBTITLE_UPDATE received while pre-warming
  const LEAD_S = 0.1;     // synced lines show this much before their audio

  const ctl = () => window.__rubiyomiCaptions;
  const sendAhead = (m) => {
    try { chrome.runtime.sendMessage(m).catch(() => {}); } catch { /* reloaded */ }
  };
  const control = (c) => {
    try { chrome.runtime.sendMessage({ type: 'ASR_CONTROL', ...c }).catch(() => {}); } catch { /* reloaded */ }
  };

  function videoKey(v) {
    const d = v.duration;
    if (!Number.isFinite(d) || d <= 0) return null;
    let u;
    try { u = new URL(location.href); } catch { return null; }
    let id = null;
    if (/(^|\.)youtube\.com$/.test(u.hostname)) {
      id = u.searchParams.get('v') || (u.pathname.match(/^\/(?:shorts|embed|live)\/([\w-]{6,})/) || [])[1] || null;
    } else if (u.hostname === 'youtu.be') {
      id = u.pathname.slice(1) || null;
    }
    const base = id ? `yt:${id}` : `${u.origin}${u.pathname}|${Math.round(d)}`;
    return `${lang}|${base}`;
  }

  const isYouTube = () => /(^|\.)youtube\.com$|^youtu\.be$/.test(location.hostname);
  const pageOf = () => `${lang}|${location.origin}${location.pathname}`;

  // The same source on the same page, played on without a seek: only its length is another one.
  function onlyLengthChanged() {
    return !isYouTube() && !needReset && playing && playing.src === video.currentSrc && playing.page === pageOf();
  }

  // Keep the lines, the line in progress and the stretch being heard; store them under the new key.
  function renameKey(k) {
    if (!k) return; // no length for the moment
    const known = videos.get(k);
    if (entry && known && known !== entry) {
      const heard = (l) => known.covered.some(([s, e]) => l.s >= s - 0.05 && l.s < e);
      entry.lines = [...known.lines, ...entry.lines.filter((l) => !heard(l))].sort((x, y) => x.s - y.s);
      for (const [s, e] of known.covered) addCovered(s, e);
    }
    if (entry) { videos.delete(key); videos.set(k, entry); } else entry = entryFor(k);
    key = k;
  }

  function entryFor(k) {
    let e = videos.get(k);
    if (e) videos.delete(k);
    else e = { lines: [], covered: [] };
    videos.set(k, e); // most recent last
    while (videos.size > MAX_VIDEOS) videos.delete(videos.keys().next().value);
    return e;
  }

  // ---- video time ----------------------------------------------------------------------

  function sample() {
    if (!video) return;
    samples.push({ w: Date.now(), ct: video.currentTime, rate: video.playbackRate || 1, paused: video.paused || video.seeking, gen });
    if (samples.length > MAX_SAMPLES) samples.splice(0, samples.length - MAX_SAMPLES + 500);
  }

  // Video time at wall-clock time w, with the seek generation it belongs to.
  function ctAt(w) {
    let lo = 0;
    let hi = samples.length - 1;
    let i = -1;
    while (lo <= hi) {
      const m = (lo + hi) >> 1;
      if (samples[m].w <= w) { i = m; lo = m + 1; } else hi = m - 1;
    }
    if (i < 0) return null;
    const a = samples[i];
    const b = samples[i + 1];
    let ct = a.ct + (a.paused ? 0 : ((w - a.w) / 1000) * a.rate);
    if (b && b.gen === a.gen) ct = Math.min(ct, Math.max(a.ct, b.ct));
    return { ct, gen: a.gen };
  }

  // ---- what was heard --------------------------------------------------------------------

  function addLine(text, startWall, endWall) {
    const a = ctAt(startWall);
    const b = ctAt(endWall);
    if (!a || !b || a.gen !== b.gen) return; // spans a seek: no place in the video
    const s = a.ct;
    const e = b.ct;
    if (!(e - s > 0.15) || e - s > 60) return;
    const lines = entry.lines;
    // Never let a late/flushed live line erase higher-accuracy look-ahead lines.
    for (let i = lines.length - 1; i >= 0; i--) {
      const o = lines[i];
      const overlap = Math.min(o.e, e) - Math.max(o.s, s);
      if (overlap > 0.5 * Math.min(o.e - o.s, e - s)) {
        if (o.ahead) return;
      }
    }
    // A new hearing of the same stretch replaces the old live one.
    for (let i = lines.length - 1; i >= 0; i--) {
      const o = lines[i];
      if (o.ahead) continue;
      const overlap = Math.min(o.e, e) - Math.max(o.s, s);
      if (overlap > 0.5 * Math.min(o.e - o.s, e - s)) lines.splice(i, 1);
    }
    let at = lines.length;
    while (at > 0 && lines[at - 1].s > s) at--;
    lines.splice(at, 0, { s, e, t: text, ahead: false });
    if (lines.length > MAX_LINES) {
      const ct = video ? video.currentTime : 0;
      lines.splice(Math.abs(lines[0].s - ct) > Math.abs(lines[lines.length - 1].s - ct) ? 0 : lines.length - 1, 1);
    }
    if (run && b.gen === run.gen && e > run.e) run.e = e;
  }

  // Lines of one look-ahead piece: they take the place of the piece's earlier draft and of live
  // lines on that stretch. Lines from another finished piece stay (this one may start in the
  // middle of their sentence), and so does the line on screen.
  function aheadPiece({ piece, draft, lines: fresh, pieceFrom, heardTo }) {
    const t = video ? video.currentTime + LEAD_S : -1;
    const onScreen = mode === 'replay' && syncedText ? entry.lines.find((o) => o.t === syncedText && o.s <= t && t < o.e + HOLD_S) : null;
    const old = entry.lines.filter((o) => {
      if (o === onScreen) return true;
      if (o.piece === piece) return false;
      const mid = (o.s + o.e) / 2;
      return !(mid >= pieceFrom && mid <= heardTo) || (o.ahead && !o.draft);
    });
    const taken = old.filter((o) => o === onScreen || (o.ahead && !o.draft && o.piece !== piece));
    const add = (fresh || []).filter((l) => l.e > l.s && !taken.some((o) => Math.min(o.e, l.e) - Math.max(o.s, l.s) > 0.5 * Math.min(o.e - o.s, l.e - l.s)));
    entry.lines = [...old, ...add.map((l) => ({ s: l.s, e: l.e, t: String(l.text), ahead: true, draft: Boolean(draft), piece }))].sort((x, y) => x.s - y.s);
  }

  function extendRun(wall) {
    const p = ctAt(wall);
    if (run && p && p.gen === run.gen && p.ct > run.e) run.e = p.ct;
  }

  function closeRun() {
    if (!run || !entry) { run = null; return; }
    if (run.e - run.s >= MIN_RUN_S) addCovered(run.s, run.e);
    run = null;
  }

  function addCovered(from, to) {
    const iv = [...entry.covered, [from, to]].sort((x, y) => x[0] - y[0]);
    const merged = [];
    for (const [s, e] of iv) {
      const last = merged[merged.length - 1];
      if (last && s <= last[1] + MERGE_GAP_S) last[1] = Math.max(last[1], e);
      else merged.push([s, e]);
    }
    entry.covered = merged;
  }

  function coveredAt(ct) {
    if (!entry) return null;
    return entry.covered.find(([s, e]) => s <= ct + 0.05 && ct < e - 0.25) || null;
  }

  function record(msg) {
    const now = Date.now();
    const audioWall = Number(msg.audioWall) || now - (Number(msg.latencyMs) || 0);
    if (!msg.isFinal && (msg.committed || msg.partial) && uttWall == null) uttWall = audioWall - 800;
    if (msg.isFinal) {
      let segs = Array.isArray(msg.segments) ? msg.segments.filter((g) => g.startWall > 0 && g.endWall > g.startWall) : [];
      if (!segs.length && String(msg.finalized || '').trim()) {
        segs = [{ text: String(msg.finalized).trim(), startWall: uttWall ?? audioWall - 2000, endWall: audioWall }];
      }
      uttWall = null;
      for (const g of segs) addLine(g.text, g.startWall, g.endWall);
      return;
    }
    if (!msg.committed && !msg.partial && !msg.isSpeech) extendRun(audioWall);
  }

  // ---- switching between hearing and replaying -------------------------------------------

  function cachedLineAt(ct) {
    if (!entry) return '';
    const t = ct + LEAD_S;
    const lines = entry.lines;
    let j = lines.length - 1;
    while (j >= 0 && lines[j].s > t) j--;
    // Split sentences can overlap by a few hundred ms: a line ends where the next begins.
    const end = j >= 0 ? Math.min(lines[j].e + HOLD_S, j + 1 < lines.length ? lines[j + 1].s : Infinity) : 0;
    return j >= 0 && t < end ? lines[j].t : '';
  }

  function enterReplay(how, ct, isSeek = false) {
    mode = 'replay';
    livePrewarmed = false;
    prewarmLiveMsg = null;
    closeRun();
    uttWall = null;
    control({ hold: true, ...how });
    const c = ctl();
    const nextText = cachedLineAt(ct);
    if (isSeek) {
      if (c) { c._clearTop(); c._clearBottom(); }
      syncedText = null;
      handoffKeep = false;
    } else if (nextText) {
      // Seamless 1-frame swap from live to synced with zero blank gap.
      syncedText = null;
      handoffKeep = false;
    } else if (c && c._bottomState !== 'empty' && c.bottomLine?.textContent?.trim()) {
      // Keep the current live line on screen briefly until the first synced line appears.
      c._clearTop();
      c._clearBottomTimer();
      c._bottomState = 'done';
      c._bottomTimer = setTimeout(() => {
        if (handoffKeep && c._bottomState === 'done') {
          c.bottomLine.classList.add('cls-empty');
          c._bottomState = 'empty';
          handoffKeep = false;
        }
        c._bottomTimer = null;
      }, 1500);
      syncedText = '';
      handoffKeep = true;
    } else {
      if (c) { c._clearTop(); c._clearBottom(); }
      syncedText = null;
      handoffKeep = false;
    }
    shown = -1;
  }

  function leaveReplay(ct, isSeek = false) {
    mode = 'live';
    const wasPrewarmed = livePrewarmed && !isSeek;
    const warmMsg = wasPrewarmed ? prewarmLiveMsg : null;
    livePrewarmed = false;
    prewarmLiveMsg = null;
    handoffKeep = false;
    if (!wasPrewarmed) {
      control({ hold: false, reset: true });
    }
    run = { s: ct, e: ct, gen };
    shown = -1;
    const c = ctl();
    if (isSeek) {
      setSynced(c, '');
      syncedText = null;
    } else if (c) {
      // Never wipe the last synced line into a blank frame while live picks up: either hand off
      // immediately to pre-warmed live text, or keep the synced line as a normal 'done' line
      // so live overwrites/fades it smoothly on the very next update.
      if (warmMsg) {
        syncedText = null;
        if (c._bottomState === 'synced') c._bottomState = 'done';
        c.updateSubtitle(warmMsg);
      } else if (syncedText && c._bottomState === 'synced') {
        syncedText = null;
        c._bottomState = 'done';
        c._clearBottomTimer();
        c._bottomTimer = setTimeout(() => {
          if (c._bottomState === 'done') {
            c.bottomLine.classList.add('cls-empty');
            c._bottomState = 'empty';
          }
          c._bottomTimer = null;
        }, 2500);
      } else {
        syncedText = null;
      }
    } else {
      syncedText = null;
    }
    c?._live?.();
  }

  // Cached and look-ahead lines play as one line in sync with the video, from its start to
  // its end, shifted earlier by LEAD_S.
  function showCached(ct) {
    const c = ctl();
    const text = cachedLineAt(ct);
    if (handoffKeep && !text) {
      c?.dot?.classList.remove('cls-speech');
      return;
    }
    if (text) handoffKeep = false;
    setSynced(c, text);
    c?.dot?.classList.remove('cls-speech');
  }

  function setSynced(c, text) {
    if (!c || text === syncedText) return;
    syncedText = text;
    c._clearTop();
    c._clearBottomTimer();
    const el = c.bottomLine;
    if (text) {
      if (window.__rubiyomiWords) window.__rubiyomiWords.setLine(el, text, { live: false });
      else el.textContent = text;
      el.classList.remove('cls-empty', 'cls-faded');
      c._bottomState = 'synced';
    } else {
      el.classList.add('cls-empty');
      c._bottomState = 'empty';
    }
  }

  // ---- the video element -----------------------------------------------------------------

  function onSeeking() {
    // Look-ahead: drop queued audio now behind the viewer.
    if (video) sendAhead({ type: 'AHEAD_SEEK', t: video.currentTime });
    gen++;
    sample();
    closeRun();
    uttWall = null;
    shown = -1;
    needReset = true;
  }

  const EVENTS = ['seeking', 'seeked', 'ratechange', 'pause', 'play', 'playing', 'durationchange'];
  function onEvent(ev) {
    if (ev.type === 'seeking') onSeeking();
    else sample();
  }

  function bindVideo(v) {
    if (video) for (const t of EVENTS) video.removeEventListener(t, onEvent, true);
    video = v || null;
    if (video) for (const t of EVENTS) video.addEventListener(t, onEvent, true);
    playing = null;
    gen++;
    needReset = true;
  }

  function switchKey(k) {
    closeRun();
    key = k;
    entry = k ? entryFor(k) : null;
    ahead = null;
    gen++;
    uttWall = null;
    shown = -1;
    if (mode === 'replay') {
      mode = 'live';
      livePrewarmed = false;
      prewarmLiveMsg = null;
      handoffKeep = false;
      control({ hold: false, reset: true });
      needReset = false;
    } else {
      needReset = true;
    }
  }

  // The bar says Live in every case; resting on it tells where the lines come from:
  //   '12 s ready ahead'            look-ahead is running and has heard this far past currentTime
  //   'Ready'                       lines kept from before or prepared ahead play; no look-ahead now
  //   '180 ms behind the sound'     (content.js) recognition on the tab's sound as it plays
  function coveredEnd(ct) {
    const iv = coveredAt(ct);
    return iv ? iv[1] : null;
  }

  // Where the lines come from now, for the bar and the popup.
  function showStatus() {
    const c = ctl();
    if (!c?.visible) return;
    let name = 'live';
    let detail = '';
    if (mode === 'replay' && video && entry) {
      const end = coveredEnd(video.currentTime);
      // Look-ahead that has come to the end of the video sends no more news.
      const runs = ahead && end != null && (ahead.idle < AHEAD_STALE_MS || end >= video.duration - 1);
      name = runs ? 'ahead' : 'cache';
      detail = runs ? `${Math.max(0, Math.floor(end - video.currentTime))} s ready ahead` : 'Ready';
    }
    const now = Date.now();
    if (name === source) sourceNext = null;
    else if (sourceNext?.name !== name) sourceNext = { name, since: now };
    else if (now - sourceNext.since >= SOURCE_HOLD_MS) {
      source = name;
      sourceNext = null;
    }
    if (name === source) c.setSource(source, detail);
  }

  // Look-ahead is working right at the edge of what it has heard: hold replay while the last
  // synced line is still on screen (so it finishes cleanly), or at most EDGE_HOLD_MS on empty
  // screen so we never stall on blank space while live is already pre-warmed.
  let edgeSince = 0;
  function aheadCatchingUp(ct) {
    if (!ahead || Date.now() - ahead.at > EDGE_FRESH_MS) return false;
    const before = entry.covered.filter(([, e]) => e <= ct + 0.25).pop();
    if (!before || ct - before[1] > EDGE_GAP_S) return false;
    if (cachedLineAt(ct)) {
      edgeSince = 0;
      return true;
    }
    if (!edgeSince) edgeSince = Date.now();
    return Date.now() - edgeSince < EDGE_HOLD_MS;
  }

  function tick() {
    const c = ctl();
    if (!c || !c.visible) return;
    // The overlay already tracks the video it sits on; look again only once a second.
    let v = c._observedVideo || video;
    if (!v || !v.isConnected || ++findTicks >= 10) {
      findTicks = 0;
      v = c._observedVideo || c._findPrimaryVideo?.()?.video || document.querySelector('video');
    }
    if (v !== video) bindVideo(v);
    if (!video) return;
    const before = samples[samples.length - 1];
    sample();
    if (ahead && before && !video.paused) ahead.idle += Date.now() - before.w;
    const k = videoKey(video);
    if (k !== key) {
      if (onlyLengthChanged()) renameKey(k);
      else switchKey(k);
    }
    if (k) playing = { src: video.currentSrc, page: pageOf() };
    if (!entry) return;

    const ct = video.currentTime;
    const dur = Number.isFinite(video.duration) ? video.duration : Infinity;
    const covered = coveredAt(ct);
    if (mode === 'live') {
      const canEnter = covered && (
        needReset ||
        covered[1] - ct >= ENTER_LEAD_S ||
        covered[1] >= dur - 0.5
      );
      if (canEnter) {
        // Played on into a covered part: finish the line in progress; after a seek drop it.
        const isSeek = needReset;
        enterReplay(isSeek ? { reset: true } : { flush: true }, ct, isSeek);
        needReset = false;
      } else if (needReset) {
        control({ reset: true });
        needReset = false;
        run = { s: ct, e: ct, gen };
      } else if (!run) {
        run = { s: ct, e: ct, gen };
      }
    } else if (needReset && !covered) {
      needReset = false;
      edgeSince = 0;
      leaveReplay(ct, true);
    } else if (!covered && !aheadCatchingUp(ct)) {
      needReset = false;
      edgeSince = 0;
      leaveReplay(ct, false);
    } else {
      needReset = false;
      if (covered) edgeSince = 0;
      // Pre-warm live silently ~2 s before covered runs out so Replay -> Live has zero blank gap.
      const rem = covered ? covered[1] - ct : 0;
      const nearEndOfVideo = covered && covered[1] >= dur - 1.0;
      if (!livePrewarmed && !nearEndOfVideo && rem <= PREWARM_LEAD_S) {
        livePrewarmed = true;
        prewarmLiveMsg = null;
        control({ hold: false, reset: true });
      } else if (livePrewarmed && covered && rem >= PREWARM_LEAD_S + 1.5) {
        livePrewarmed = false;
        prewarmLiveMsg = null;
        control({ hold: true, reset: true });
      }
    }
    if (mode === 'replay') showCached(ct);
  }

  setInterval(() => {
    tick();
    showStatus();
  }, TICK_MS);

  window.__rubiyomiSubs = {
    // A SUBTITLE_UPDATE from the engine: store it; false = do not show it (a cached part plays).
    live(msg) {
      if (!entry) return true;
      if (mode === 'replay') {
        if (msg.flushed) record(msg);
        if (livePrewarmed) {
          const txt = msg.isFinal
            ? String(msg.finalized || '').trim()
            : `${msg.committed || ''}${msg.partial || ''}`.trim();
          if (txt) prewarmLiveMsg = msg;
          record(msg);
        }
        return false;
      }
      record(msg);
      return true;
    },
    stop() {
      closeRun();
      ahead = null;
      syncedText = null;
      handoffKeep = false;
      livePrewarmed = false;
      prewarmLiveMsg = null;
      mode = 'live';
      source = 'live';
      sourceNext = null;
      ctl()?.setSource('live');
      needReset = true;
      shown = -1;
    },
    // A look-ahead source (a second player of the same video ahead of this one) hands in
    // lines already placed in video time, and the stretch it has heard.
    aheadStart(from) { ahead = { source: String(from || 'ahead'), at: Date.now(), idle: 0 }; },
    // From the engine worker (ahead.js): lines in media time and how far it has heard.
    aheadUpdate(msg) {
      if (refused) return false;
      if (!entry) return true;
      ahead = { source: 'mse', at: Date.now(), idle: 0 };
      if (msg.piece) aheadPiece(msg);
      else for (const l of msg.lines || []) this.aheadLine(l.text, l.s, l.e);
      if (msg.heardTo > msg.from) this.aheadCovered(msg.from, msg.heardTo);
      return true;
    },
    // Copy protection (ahead_tap.js): the lines kept so far go, on screen too, and captions are live.
    aheadRefuse() {
      refused = true;
      ahead = null;
      videos.clear();
      if (entry) entry = entryFor(key);
      if (mode === 'replay' && video) leaveReplay(video.currentTime, true);
      const c = ctl();
      if (c) { c._clearTop(); c._clearBottom(); }
      syncedText = null;
      window.__rubiyomiWords?.reset();
    },
    aheadStop() { ahead = null; },
    aheadLine(text, s, e) {
      if (!entry || !(e > s)) return;
      const lines = entry.lines;
      for (let i = lines.length - 1; i >= 0; i--) {
        const o = lines[i];
        if (Math.min(o.e, e) - Math.max(o.s, s) > 0.5 * Math.min(o.e - o.s, e - s)) lines.splice(i, 1);
      }
      let at = lines.length;
      while (at > 0 && lines[at - 1].s > s) at--;
      lines.splice(at, 0, { s, e, t: String(text), ahead: true });
    },
    aheadCovered(s, e) {
      if (!entry || !(e > s)) return;
      const keep = run;
      run = { s, e, gen: -1 };
      closeRun();
      run = keep;
    },
    // For tests and the curious.
    state() {
      return {
        key, mode, gen, ahead: Boolean(ahead),
        run: run && { s: run.s, e: run.e },
        lines: entry ? entry.lines.map((l) => ({ ...l })) : [],
        covered: entry ? entry.covered.map((x) => [...x]) : [],
      };
    },
  };
})();
