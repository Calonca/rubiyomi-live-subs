/**
 * content.js — Shadow-DOM isolated live subtitle overlay injected on demand into the active tab.
 *
 * Features:
 *   - Idempotent injection guard (safe across repeated starts or tab navigations)
 *   - Full CSS isolation via Shadow DOM (#cohere-live-sub-host)
 *   - Auto-anchors over the active visible <video> element (or viewport bottom for audio tabs)
 *   - Re-parents automatically into document.fullscreenElement so subtitles work in fullscreen video
 *   - Smooth upward-scrolling 2-line caption stage:
 *       * Uniform font size, weight, and clear color across all lines (no mid-sentence color split)
 *       * Left-aligned inside fixed-width/fixed-height slots so text never jumps horizontally or vertically
 *       * Active sentence always streams at the bottom; when the next sentence starts, the finished line
 *         smoothly scrolls up into the top slot and softly fades to 0.72 after 1.8s of new speech
 *   - Draggable, with a small bar (smaller and larger text, back to the first position, stop); the
 *     size and the position are kept in chrome.storage.local
 */

(() => {
  if (window.__rubiyomiCaptions) {
    return;
  }

  const HOST_ID = 'cohere-live-sub-host';
  const PREFS_KEY = 'asrOverlayPrefs';
  const FADE_AFTER_NEW_SPEECH_MS = 1800;
  const FADE_OUT_MS = 8000;
  const SILENCE_CLEAR_MS = 10000;
  const POINTER_GRACE_MS = 300; // from a word to its card, over the gap between them
  // The sizes to choose from: by 2 up to 40, by 4 above.
  const FONT_SIZES = [14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80];
  const MIN_FONT_PX = FONT_SIZES[0];
  const MAX_FONT_PX = FONT_SIZES.at(-1);
  const DEFAULT_FONT_PX = 22;
  // How wide a row has to be, in letters, for a whole line to fit in two rows. A line has up to 24
  // characters in Japanese and Chinese, and 62 narrower ones in languages with spaces.
  const rowLetters = (lang) => (/^(ja|zh)/.test(lang) ? 15.5 : 20.5);
  const LINE_PADDING_PX = 28;

  const CSS = `
    :host {
      all: initial;
      position: fixed;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      z-index: 2147483647;
      font-family: "Noto Sans JP", "Hiragino Kaku Gothic ProN", "Yu Gothic UI", "Inter", system-ui, -apple-system, sans-serif;
      -webkit-font-smoothing: antialiased;
    }

    .cls-root {
      position: fixed;
      left: 0;
      top: 0;
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      gap: 8px;
      pointer-events: auto;
      user-select: none;
      opacity: 1;
      transition: opacity 180ms ease;
      box-sizing: border-box;
    }

    .cls-root.cls-hidden {
      opacity: 0;
      pointer-events: none;
      visibility: hidden;
    }

    .cls-root.cls-dragging {
      cursor: grabbing;
    }

    .cls-pill {
      display: inline-flex;
      align-items: center;
      height: 44px;
      padding: 0 4px 0 14px;
      border-radius: 10px;
      background: #1f1b16;
      color: #f5f0e7;
      font-size: 13px;
      cursor: grab;
      box-sizing: border-box;
      flex: 0 0 auto;
    }

    .cls-dragging .cls-pill {
      cursor: grabbing;
    }

    .cls-dot {
      width: 8px;
      height: 8px;
      margin-right: 7px;
      border-radius: 4px;
      background: #e8a33d;
      flex: 0 0 auto;
    }

    .cls-dot.cls-loading {
      animation: cls-pulse 0.9s ease-in-out infinite;
    }

    .cls-dot.cls-error,
    .cls-dot.cls-error + .cls-status-text {
      color: #ffb4a6;
    }

    .cls-dot.cls-error {
      background: currentColor;
    }

    @keyframes cls-pulse {
      50% { opacity: 0.4; }
    }

    .cls-status-text {
      margin-right: 8px;
      color: #e8a33d;
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }

    .cls-btn {
      appearance: none;
      display: flex;
      align-items: center;
      justify-content: center;
      width: 40px;
      height: 44px;
      padding: 0;
      border: 0;
      border-radius: 8px;
      background: transparent;
      color: #f5f0e7;
      font: inherit;
      font-size: 12px;
      cursor: pointer;
    }

    .cls-btn[hidden] {
      display: none;
    }

    .cls-btn.cls-larger {
      font-size: 18px;
    }

    .cls-btn:hover {
      background: rgba(245, 240, 231, 0.1);
    }

    .cls-btn:focus-visible {
      outline: 2px solid #e8a33d;
      outline-offset: -4px;
    }

    .cls-btn svg {
      width: 18px;
      height: 18px;
      fill: none;
      stroke: currentColor;
      stroke-width: 1.8;
      stroke-linecap: round;
      stroke-linejoin: round;
    }

    /* Fixed 2-slot upward-scrolling stage: newest line at bottom, old line scrolls cleanly to top */
    .cls-stage {
      --cls-slot-h: calc(var(--cls-font-size, 22px) * 1.42 * 2 + 12px);
      --cls-slot-step: calc(var(--cls-slot-h) + 6px);
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      gap: 6px;
      width: 100%;
      cursor: grab;
      box-sizing: border-box;
    }

    .cls-stage:active {
      cursor: grabbing;
    }

    .cls-slot {
      width: 100%;
      height: var(--cls-slot-h);
      display: flex;
      align-items: flex-start;
      justify-content: flex-start;
      box-sizing: border-box;
      overflow: visible;
    }

    @keyframes cls-scroll-up {
      from {
        transform: translate3d(0, var(--cls-slot-step), 0);
      }
      to {
        transform: translate3d(0, 0, 0);
      }
    }

    /* Uniform font size, uniform weight, uniform color — only opacity fades softly on old text */
    .cls-line {
      position: relative;
      z-index: 2;
      display: inline-block;
      width: fit-content;
      max-width: 100%;
      padding: 6px 14px;
      border-radius: 10px;
      background: rgba(15, 13, 10, 0.88);
      box-shadow: 0 3px 14px rgba(0, 0, 0, 0.45);
      font-size: var(--cls-font-size, 22px);
      font-weight: 500;
      color: #f8fafc;
      text-align: left;
      word-break: break-word;
      overflow-wrap: anywhere;
      line-height: 1.42;
      letter-spacing: 0.015em;
      text-shadow: 0 1px 3px rgba(0, 0, 0, 0.92), 0 0 1px rgba(0, 0, 0, 0.95);
      opacity: 1;
      transition: opacity 420ms ease;
      box-sizing: border-box;
    }

    .cls-line.cls-scrolling-up {
      animation: cls-scroll-up 240ms cubic-bezier(0.22, 1, 0.36, 1);
    }

    .cls-line.cls-faded {
      z-index: 1;
      opacity: 0.72;
    }

    .cls-line.cls-empty {
      opacity: 0;
      pointer-events: none;
    }

    .cls-error-banner {
      max-width: 440px;
      padding: 6px 12px;
      border-radius: 8px;
      background: #1f1b16;
      color: #ffb4a6;
      font-size: 13px;
      line-height: 1.35;
      text-align: left;
    }

    .cls-error-banner:empty {
      display: none;
    }

    /* Japanese words, coloured by the state of their flashcard (Rubiyomi's palette for
       a dark page, as captions are light text on dark). A word whose state is not known keeps the
       caption's own colour. A click opens the word's card. */
    .rw-word { cursor: pointer; border-radius: 3px; }
    .rw-word:hover { background: rgba(255, 255, 255, 0.12); }
    .rw-word[data-state="known"] { color: #69c67a; }
    .rw-word[data-state="never-forget"] { color: #4db6ac; }
    .rw-word[data-state="learning"] { color: #e7b95a; }
    .rw-word[data-state="due"] { color: #ef9a55; }
    .rw-word[data-state="failed"] { color: #e06c6c; }
    .rw-word[data-state="new"] { color: #6ba8e8; }
    .rw-word[data-state="not-in-deck"] { color: #8a93a3; }
    .rw-word[data-state="locked"] { color: #9b8ec4; }
    .rw-word[data-state="redundant"] { color: #7f8896; }
    .rw-word[data-state="suspended"] { color: #6d737d; }
    .rw-word[data-state="blacklisted"] { color: #585e68; }

    /* While subtitles run the bar shows only when the pointer is over them. */
    .cls-root.cls-quiet .cls-pill { opacity: 0; transition: opacity 150ms ease; }
    .cls-root.cls-quiet:hover .cls-pill, .cls-root.cls-quiet:focus-within .cls-pill, .cls-root.cls-quiet.cls-dragging .cls-pill { opacity: 1; }
    /* One line: a new line writes on top of the previous one, which fades away underneath. */
    .cls-stage { display: grid; }
    .cls-stage > .cls-slot { grid-area: 1 / 1; }
    .cls-stage > .cls-error-banner { grid-area: 1 / 1; z-index: 3; align-self: start; }
    .cls-root.cls-frozen .cls-line { animation-play-state: paused; }
    .cls-line.cls-under { z-index: 1; animation: cls-under-fade 1500ms ease-in forwards; -webkit-mask-image: linear-gradient(to right, transparent 0, transparent calc(var(--cls-wipe, 0px) - 12px), rgba(0,0,0,0.1) calc(var(--cls-wipe, 0px) + 4px), #000 calc(var(--cls-wipe, 0px) + var(--cls-font-size, 22px) * 4)); mask-image: linear-gradient(to right, transparent 0, transparent calc(var(--cls-wipe, 0px) - 12px), rgba(0,0,0,0.1) calc(var(--cls-wipe, 0px) + 4px), #000 calc(var(--cls-wipe, 0px) + var(--cls-font-size, 22px) * 4)); }
    @keyframes cls-under-fade { from { opacity: 0.9; } to { opacity: 0; } }
    .cls-slot-bottom .cls-line { background: rgba(15, 13, 10, 0.95); }
  `;

  // Japanese lines get their words coloured and clickable (words_ui.js); other text is
  // written as it is.
  const writeLine = (el, text, live = false) => {
    if (window.__rubiyomiWords) window.__rubiyomiWords.setLine(el, text, { live });
    else if (el.textContent !== text) el.textContent = text;
  };

  // What the bar says the lines come from (subs_cache.js).
  const SOURCES = { live: 'Live', ahead: 'Look-ahead', cache: 'Cached' };
  const NO_AHEAD = 'Copy-protected video: look-ahead is off.';

  class LiveSubtitleOverlay {
    constructor() {
      this.visible = false;
      this.state = 'idle';
      this.prefs = {
        fontSize: DEFAULT_FONT_PX,
        offsetX: 0,
        offsetY: 0,
      };

      // Fixed 2-slot upward-scrolling state: top = previous line, bottom = current line
      this._topState = 'empty'; // 'empty' | 'done' | 'faded'
      this._bottomState = 'empty'; // 'empty' | 'live' | 'done'
      this._topTimer = null;
      this._bottomTimer = null;
      this.pointedAt = false; // the pointer is on a line or on the word card, or the subtitles are frozen
      this._over = false; // the pointer alone
      this.frozen = false; // the video stands still for the word card (freeze)
      this._held = []; // SUBTITLE_UPDATEs that came meanwhile
      this._waiting = new Map(); // '_topTimer' | '_bottomTimer' -> { ms, run } (_afterPointer)
      this._leaveTimer = null;
      this.fadeDelayMs = FADE_AFTER_NEW_SPEECH_MS;
      this._rafId = 0;
      this._dragState = null;
      this._saveTimer = null;
      this._lastLatencyMs = null;
      this._resizeObserver = null;
      this._observedVideo = null;
      this._videoPollTimer = null;
      this._lastBoxKey = '';
      this.shownSize = DEFAULT_FONT_PX; // the size chosen, or less in a small player

      this._mount();
      this._loadPrefs();
      this._bindGlobalListeners();
    }

    _mount() {
      const existing = document.getElementById(HOST_ID);
      if (existing) existing.remove();

      this.host = document.createElement('div');
      this.host.id = HOST_ID;
      this.shadow = this.host.attachShadow({ mode: 'open' });

      const style = document.createElement('style');
      style.textContent = CSS;
      this.shadow.appendChild(style);

      this.root = document.createElement('div');
      this.root.className = 'cls-root cls-hidden';
      // Clicking our controls must not take keyboard focus: the player keeps it, so its own
      // keys (F for full screen, space, arrows) still work after a click on the captions.
      this.root.addEventListener('mousedown', (e) => e.preventDefault());
      this.root.style.setProperty('--cls-font-size', `${this.prefs.fontSize}px`);

      // The small bar above the subtitles: what is going on, smaller and larger text, stop. It
      // is also what the subtitles are dragged by; once moved, it has a button back.
      this.pill = document.createElement('div');
      this.pill.className = 'cls-pill';
      this.pill.title = 'Drag to move the subtitles';
      this.dot = document.createElement('span');
      this.dot.className = 'cls-dot';
      this.statusText = document.createElement('span');
      this.statusText.className = 'cls-status-text';

      const button = (label, content, onClick) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'cls-btn';
        b.title = label;
        b.setAttribute('aria-label', label);
        b.append(content);
        b.addEventListener('click', (e) => {
          e.stopPropagation();
          onClick();
        });
        return b;
      };
      const icon = (path) => {
        const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
        svg.setAttribute('viewBox', '0 0 24 24');
        const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
        p.setAttribute('d', path);
        svg.append(p);
        return svg;
      };
      const smaller = button('Smaller text', 'A', () => this.adjustFontSize(-1));
      const larger = button('Larger text', 'A', () => this.adjustFontSize(1));
      larger.classList.add('cls-larger');
      this.resetBtn = button('Back to the first position', icon('M4 10a8 8 0 1 1 1 7M4 4v6h6'), () => {
        this.prefs.offsetX = 0;
        this.prefs.offsetY = 0;
        this._savePrefsDebounced();
        this.reposition();
      });
      const stop = button('Stop subtitles', icon('M6 6l12 12M18 6L6 18'), () => {
        this.hide();
        try {
          chrome.runtime.sendMessage({ type: 'OVERLAY_CLOSE_REQUEST' }).catch(() => {});
        } catch { /* the extension was reloaded */ }
      });
      this.pill.append(this.dot, this.statusText, smaller, larger, this.resetBtn, stop);
      this.running = true;
      this.source = 'live';
      this.sourceDetail = '';
      this._setStatus('Live');

      // Fixed 2-slot upward-scrolling stage (top = previous scrolled line, bottom = active line)
      this.stage = document.createElement('div');
      this.stage.className = 'cls-stage';

      this.slotWrappers = [];
      this.slotLines = [];
      const slotNames = ['top', 'bottom'];
      for (let i = 0; i < 2; i++) {
        const wrap = document.createElement('div');
        wrap.className = `cls-slot cls-slot-${slotNames[i]}`;
        const line = document.createElement('div');
        line.className = 'cls-line cls-empty';
        line.dataset.slot = slotNames[i];
        wrap.appendChild(line);
        this.slotWrappers.push(wrap);
        this.slotLines.push(line);
        this.stage.appendChild(wrap);
      }

      this.topLine = this.slotLines[0];
      this.bottomLine = this.slotLines[1];
      // Compatibility alias pointing to the latest finalized line element
      this.historyLine = this.bottomLine;

      this.errorBanner = document.createElement('div');
      this.errorBanner.className = 'cls-error-banner';

      this.stage.appendChild(this.errorBanner);
      this.root.append(this.pill, this.stage);
      this.shadow.appendChild(this.root);
      window.__rubiyomiWords?.attach(this.shadow);

      this._attachToContainer();
      this._bindDrag(this.pill);
      this._bindDrag(this.stage);
    }

    _attachToContainer() {
      const fsEl = document.fullscreenElement || document.webkitFullscreenElement;
      const target = fsEl || document.documentElement || document.body;
      if (target && this.host.parentNode !== target) {
        target.appendChild(this.host);
      }
    }

    _loadPrefs() {
      try {
        if (typeof chrome !== 'undefined' && chrome.storage?.local) {
          chrome.storage.onChanged.addListener((changes) => {
            if (!changes.asrConfig) return;
            this.lang = changes.asrConfig.newValue?.lang;
            this.pauseOnWord = changes.asrConfig.newValue?.pauseOnWord;
            this.reposition();
          });
          chrome.storage.local.get([PREFS_KEY, 'asrConfig'], (data) => {
            this.lang = data?.asrConfig?.lang;
            this.pauseOnWord = data?.asrConfig?.pauseOnWord;
            const p = data?.[PREFS_KEY] || {};
            if (Number.isFinite(p.fontSize)) {
              this.prefs.fontSize = Math.min(MAX_FONT_PX, Math.max(MIN_FONT_PX, p.fontSize));
            }
            if (Number.isFinite(p.offsetX)) this.prefs.offsetX = p.offsetX;
            if (Number.isFinite(p.offsetY)) this.prefs.offsetY = p.offsetY;
            this.reposition();
          });
        }
      } catch { /* ignore */ }
    }

    _savePrefsDebounced() {
      if (this._saveTimer) clearTimeout(this._saveTimer);
      this._saveTimer = setTimeout(() => {
        try {
          if (typeof chrome !== 'undefined' && chrome.storage?.local) {
            chrome.storage.local.set({ [PREFS_KEY]: { ...this.prefs } });
          }
        } catch { /* ignore */ }
      }, 150);
    }

    /** The next larger (1) or smaller (-1) size. */
    adjustFontSize(direction) {
      const { fontSize } = this.prefs;
      if (direction > 0) {
        if (this.shownSize < fontSize) return; // as large as this player allows
        this.prefs.fontSize = FONT_SIZES.find((s) => s > fontSize) ?? MAX_FONT_PX;
      } else {
        const seen = Math.min(fontSize, this.shownSize);
        this.prefs.fontSize = FONT_SIZES.findLast((s) => s < seen) ?? MIN_FONT_PX;
      }
      this._savePrefsDebounced();
      this.reposition();
    }

    _bindDrag(handleEl) {
      handleEl.addEventListener('pointerdown', (e) => {
        if (e.button !== 0) return;
        if (e.target.closest?.('button')) return;
        e.preventDefault();
        // A press that hardly moves is a click (on a word, say); past a few pixels it drags.
        this._dragState = {
          pointerId: e.pointerId,
          startX: e.clientX,
          startY: e.clientY,
          origOffsetX: this.prefs.offsetX,
          origOffsetY: this.prefs.offsetY,
          moved: false,
        };
        // On the bar at once; not on a line, where the word pressed must get its click.
        if (handleEl === this.pill) handleEl.setPointerCapture?.(e.pointerId);
      });

      handleEl.addEventListener('pointermove', (e) => {
        if (!this._dragState || e.pointerId !== this._dragState.pointerId) return;
        if (!this._dragState.moved) {
          if (Math.hypot(e.clientX - this._dragState.startX, e.clientY - this._dragState.startY) < 5) return;
          this._dragState.moved = true;
          this.root.classList.add('cls-dragging');
          handleEl.setPointerCapture?.(e.pointerId);
        }
        this.prefs.offsetX = this._dragState.origOffsetX + (e.clientX - this._dragState.startX);
        this.prefs.offsetY = this._dragState.origOffsetY + (e.clientY - this._dragState.startY);
        this.reposition();
      });

      const endDrag = (e) => {
        if (!this._dragState || e.pointerId !== this._dragState.pointerId) return;
        this._dragState = null;
        this.root.classList.remove('cls-dragging');
        this._savePrefsDebounced();
      };
      handleEl.addEventListener('pointerup', endDrag);
      handleEl.addEventListener('pointercancel', endDrag);
    }

    _bindGlobalListeners() {
      const scheduleReposition = () => {
        if (!this.visible || this._rafId) return;
        this._rafId = requestAnimationFrame(() => {
          this._rafId = 0;
          this.reposition();
        });
      };

      this._onFullscreen = () => {
        this._attachToContainer();
        this._setPointedAt(false); // the pointer's next event says where it is now
        scheduleReposition();
      };
      this._onResize = scheduleReposition;
      this._onScroll = scheduleReposition;

      document.addEventListener('fullscreenchange', this._onFullscreen, true);
      document.addEventListener('webkitfullscreenchange', this._onFullscreen, true);
      window.addEventListener('resize', this._onResize, { passive: true });
      window.addEventListener('scroll', this._onScroll, { passive: true });

      // Use ResizeObserver ONLY on the anchored <video> (zero per-frame layout thrash on YouTube/Twitch DOM mutations!)
      if (typeof ResizeObserver !== 'undefined') {
        this._resizeObserver = new ResizeObserver(() => scheduleReposition());
      }
      this._scheduleReposition = scheduleReposition;
    }

    // Where the pointer is. The window does not hear of moves between two elements of the same
    // shadow root, so that has its own listener. Both hear of a line that comes or goes under a
    // still pointer.
    _watchPointer(watch) {
      this._onPointer ??= (e) => {
        if (e.type === 'pointerout' && e.relatedTarget) return; // only when it leaves the window
        const on = e.type !== 'pointerout' && e.pointerType !== 'touch' && (this._dragState?.moved
          || e.composedPath().some((n) => this.slotLines.includes(n) || n.classList?.contains('rubiyomi-word-card')));
        if (on) this._setPointedAt(true);
        else if (this._over) this._leaveTimer ??= setTimeout(() => this._setPointedAt(false), POINTER_GRACE_MS);
      };
      this._onHidden ??= () => { if (document.hidden) this._setPointedAt(false); };
      const change = watch ? 'addEventListener' : 'removeEventListener';
      for (const type of ['pointerover', 'pointermove', 'pointerout']) window[change](type, this._onPointer, true);
      this.shadow[change]('pointerover', this._onPointer, true);
      document[change]('visibilitychange', this._onHidden);
      if (!watch) this._setPointedAt(false);
    }

    _setPointedAt(on) {
      clearTimeout(this._leaveTimer);
      this._leaveTimer = null;
      this._over = on;
      on ||= this.frozen;
      if (on === this.pointedAt) return;
      this.pointedAt = on;
      for (const [timer, { ms, run }] of this._waiting) {
        clearTimeout(this[timer]);
        this[timer] = on ? -1 : setTimeout(run, ms);
      }
    }

    /**
     * Keeps the subtitles as they are while the video stands still for a word: the sound before the
     * pause is still being written, and would take the place of the line with the word. What
     * comes meanwhile is shown after it, unless `drop`.
     */
    freeze(on, { drop = false } = {}) {
      if (on === this.frozen) return;
      this.frozen = on;
      this.root.classList.toggle('cls-frozen', on);
      this._setPointedAt(this._over);
      if (this._topState === 'under') {
        if (on) this._clearTopTimer();
        else this._endUnderLater();
      }
      if (on) return;
      const held = this._held;
      this._held = [];
      if (!drop && this.visible) for (const msg of held) this.updateSubtitle(msg);
    }

    _hold(msg) {
      // Only the latest state of a sentence still being heard counts.
      if (this._held.length && !this._held.at(-1).isFinal) this._held.pop();
      this._held.push(msg);
    }

    // Runs `then` after `ms`. While the subtitles are pointed at it waits, and the time starts
    // again in full once the pointer has left.
    _afterPointer(timer, ms, then) {
      clearTimeout(this[timer]);
      const run = () => {
        this._waiting.delete(timer);
        this[timer] = null;
        then();
      };
      this._waiting.set(timer, { ms, run });
      this[timer] = this.pointedAt ? -1 : setTimeout(run, ms);
    }

    /** Takes the finished line off the screen after `ms`. */
    _emptyBottomAfter(ms) {
      this._afterPointer('_bottomTimer', ms, () => {
        if (this._bottomState !== 'done') return;
        this.bottomLine.classList.add('cls-empty');
        this._bottomState = 'empty';
      });
    }

    _syncVideoObserver(videoEl) {
      if (this._observedVideo === videoEl) return;
      if (this._resizeObserver && this._observedVideo) {
        try { this._resizeObserver.unobserve(this._observedVideo); } catch { /* ignore */ }
      }
      this._observedVideo = videoEl || null;
      if (this._resizeObserver && this._observedVideo) {
        try { this._resizeObserver.observe(this._observedVideo); } catch { /* ignore */ }
      }
    }

    _startVideoPoll() {
      if (this._videoPollTimer) return;
      // Low-frequency check (1.2s) only to catch SPA video swaps or video removal
      this._videoPollTimer = setInterval(() => {
        if (!this.visible) return;
        const anchor = this._findPrimaryVideo();
        const vid = anchor ? anchor.video : null;
        if (vid !== this._observedVideo) {
          this.reposition();
        }
      }, 1200);
    }

    _stopVideoPoll() {
      if (this._videoPollTimer) {
        clearInterval(this._videoPollTimer);
        this._videoPollTimer = null;
      }
      this._syncVideoObserver(null);
    }

    _findPrimaryVideo() {
      const fsEl = document.fullscreenElement || document.webkitFullscreenElement;
      const scope = fsEl && fsEl.querySelectorAll ? fsEl : document;
      let videos = [];
      if (fsEl && fsEl.tagName === 'VIDEO') {
        videos = [fsEl];
      } else {
        videos = Array.from(scope.querySelectorAll('video'));
      }

      const vw = window.innerWidth || 1280;
      const vh = window.innerHeight || 720;
      let best = null;
      let bestScore = 0;

      for (const v of videos) {
        const rect = v.getBoundingClientRect();
        if (rect.width < 160 || rect.height < 90) continue;
        const visW = Math.max(0, Math.min(rect.right, vw) - Math.max(rect.left, 0));
        const visH = Math.max(0, Math.min(rect.bottom, vh) - Math.max(rect.top, 0));
        const area = visW * visH;
        if (area < 160 * 90) continue;

        const style = getComputedStyle(v);
        if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) {
          continue;
        }
        const playingBoost = (!v.paused && !v.ended) || v === standing ? 1.5 : 1.0;
        const score = area * playingBoost;
        if (score > bestScore) {
          bestScore = score;
          best = { video: v, rect };
        }
      }
      return best;
    }

    _expectedFixedHeight() {
      const slotH = this.shownSize * 1.42 * 2 + 12;
      // the bar, a gap and one slot (the new line writes over the previous one)
      return Math.ceil(44 + 8 + slotH);
    }

    reposition() {
      this.resetBtn.hidden = !this.prefs.offsetX && !this.prefs.offsetY;
      const vw = window.innerWidth || 1280;
      const vh = window.innerHeight || 720;
      const anchor = this._findPrimaryVideo();
      this._syncVideoObserver(anchor ? anchor.video : null);

      let baseCenterX;
      let baseBottomY;
      let topY = 8;
      let room; // the width there is

      if (anchor) {
        const r = anchor.rect;
        const visLeft = Math.max(8, r.left);
        const visRight = Math.min(vw - 8, r.right);
        const visBottom = Math.min(vh - 8, r.bottom);
        const visW = Math.max(240, visRight - visLeft);
        baseCenterX = (visLeft + visRight) * 0.5;
        const bottomMargin = Math.max(36, Math.min(68, r.height * 0.09));
        baseBottomY = Math.max(60, visBottom - bottomMargin);
        topY = Math.max(8, r.top);
        room = visW - 32;
      } else {
        baseCenterX = vw * 0.5;
        baseBottomY = vh - 36;
        room = vw * 0.84;
      }

      // The size chosen, or the largest one with which the bar and two rows fit in the player.
      const letters = rowLetters(this.lang);
      const widest = (room - LINE_PADDING_PX) / letters;
      const highest = (baseBottomY - topY - 44 - 8 - 12) / (1.42 * 2);
      this.shownSize = Math.max(MIN_FONT_PX, Math.min(this.prefs.fontSize, Math.floor(widest), Math.floor(highest)));
      this.root.style.setProperty('--cls-font-size', `${this.shownSize}px`);
      const stageW = Math.max(240, Math.min(Math.max(860, this.shownSize * letters + LINE_PADDING_PX), room));

      const boxW = Math.round(stageW);
      const boxH = this._expectedFixedHeight();

      let targetLeft = (baseCenterX - boxW * 0.5) + this.prefs.offsetX;
      let targetTop = (baseBottomY - boxH) + this.prefs.offsetY;

      targetLeft = Math.min(Math.max(8, vw - boxW - 8), Math.max(8, targetLeft));
      targetTop = Math.min(Math.max(8, vh - boxH - 8), Math.max(8, targetTop));

      const rLeft = Math.round(targetLeft);
      const rTop = Math.round(targetTop);
      const boxKey = `${boxW},${rLeft},${rTop}`;
      if (boxKey === this._lastBoxKey) return;
      this._lastBoxKey = boxKey;

      this.root.style.width = `${boxW}px`;
      this.root.style.left = `${rLeft}px`;
      this.root.style.top = `${rTop}px`;
    }

    _clearTopTimer() {
      this._waiting.delete('_topTimer');
      if (this._topTimer) {
        clearTimeout(this._topTimer);
        this._topTimer = null;
      }
    }

    _clearBottomTimer() {
      this._waiting.delete('_bottomTimer');
      if (this._bottomTimer) {
        clearTimeout(this._bottomTimer);
        this._bottomTimer = null;
      }
    }

    // How far the new line has written over the old one (it fades harder left of there; the
    // rest, not yet overwritten, stays easier to finish reading).
    _trackWipe() {
      if (this._topState !== 'under') return;
      this.topLine.style.setProperty('--cls-wipe', `${this.bottomLine.offsetWidth}px`);
    }

    _scrollBottomToTop(text) {
      this._clearTopTimer();
      this._clearBottomTimer();
      // One line: the finished line stays where it was, under the new one, and fades away.
      const el = this.topLine;
      writeLine(el, text);
      el.classList.remove('cls-empty', 'cls-faded', 'cls-scrolling-up', 'cls-under');
      void el.offsetWidth; // restart the fade
      el.style.setProperty('--cls-wipe', '0px');
      el.classList.add('cls-under');
      this._topState = 'under';
      this._endUnderLater();
    }

    _endUnderLater() {
      this._topTimer = setTimeout(() => {
        this._topTimer = null;
        if (this._topState !== 'under') return;
        this.topLine.classList.remove('cls-under');
        this.topLine.classList.add('cls-empty');
        this._topState = 'empty';
      }, 1550);
    }

    _scheduleTopFade() {
      this._clearTopTimer();
      const el = this.topLine;
      this._afterPointer('_topTimer', this.fadeDelayMs, () => {
        if (this._topState !== 'done') return;
        el.classList.add('cls-faded');
        this._topState = 'faded';
        this._afterPointer('_topTimer', FADE_OUT_MS, () => {
          if (this._topState !== 'faded') return;
          el.classList.add('cls-empty');
          this._topState = 'empty';
        });
      });
    }

    _setBottomLive(text) {
      this._clearBottomTimer();
      if (this._bottomState === 'done') {
        const prev = this.bottomLine.textContent.trim();
        if (prev) {
          this._scrollBottomToTop(prev);
        }
      } else if (this._bottomState !== 'live' && this._topState === 'done' && !this._topTimer) {
        this._scheduleTopFade();
      }
      writeLine(this.bottomLine, text, true);
      this.bottomLine.classList.remove('cls-empty', 'cls-faded');
      this._bottomState = 'live';
      this._trackWipe();
    }

    _setBottomDone(text) {
      this._clearBottomTimer();
      if (this._bottomState === 'done') {
        const prev = this.bottomLine.textContent.trim();
        if (prev) {
          this._scrollBottomToTop(prev);
        }
      }
      if (text) writeLine(this.bottomLine, text);
      this.bottomLine.classList.remove('cls-empty', 'cls-faded');
      this._bottomState = 'done';
      this.historyLine = this.bottomLine;
      this._trackWipe();
      // Only clear on prolonged silence if no further speech arrives
      this._emptyBottomAfter(SILENCE_CLEAR_MS);
    }

    _clearBottom() {
      this._clearBottomTimer();
      this.bottomLine.classList.remove('cls-faded');
      this.bottomLine.classList.add('cls-empty');
      writeLine(this.bottomLine, '');
      this._bottomState = 'empty';
    }

    _clearTop() {
      this._clearTopTimer();
      this.topLine.classList.remove('cls-faded', 'cls-scrolling-up', 'cls-under');
      this.topLine.classList.add('cls-empty');
      writeLine(this.topLine, '');
      this._topState = 'empty';
    }

    show(initialStatus = {}) {
      this._attachToContainer();
      this.visible = true;
      this.root.classList.remove('cls-hidden');
      this._watchPointer(true);
      if (initialStatus.state || initialStatus.error || initialStatus.progress) {
        this.updateStatus(initialStatus);
      }
      this.reposition();
      this._startVideoPoll();
    }

    hide() {
      window.__rubiyomiWords?.close();
      this.visible = false;
      this.root.classList.add('cls-hidden');
      this._watchPointer(false);
      this._stopVideoPoll();
      this._clearTop();
      this._clearBottom();
      this.errorBanner.textContent = '';
    }

    /** What the bar says; `detail` shows when the pointer rests on it. */
    _setStatus(text, detail = '') {
      if (this.statusText.textContent !== text) this.statusText.textContent = text;
      if (this.statusText.title !== detail) this.statusText.title = detail;
    }

    /** Where the lines come from, as subs_cache.js sees it: 'live', 'ahead' or 'cache'. */
    setSource(source, detail = '') {
      this.source = source;
      this.sourceDetail = detail;
      this.root.dataset.source = source;
      if (this.running) this._showSource();
    }

    _showSource() {
      const live = this.source === 'live';
      const detail = live && this._lastLatencyMs !== null ? `${Math.round(this._lastLatencyMs)} ms behind the sound` : this.sourceDetail;
      const note = window.__rubiyomiAheadTap?.isProtected() ? NO_AHEAD : '';
      this._setStatus(SOURCES[this.source], [detail, note].filter(Boolean).join('. '));
    }

    updateStatus({ state, progress, error } = {}) {
      if (state) this.state = state;
      this.root.classList.toggle('cls-quiet', this.state === 'running' && !error);
      this.dot.classList.remove('cls-speech', 'cls-loading', 'cls-error');
      this.running = !error && !['downloading', 'starting', 'loading'].includes(this.state);

      if (error) {
        this.dot.classList.add('cls-error');
        this._setStatus('Problem');
        this.errorBanner.textContent = String(error);
        return;
      }

      this.errorBanner.textContent = '';

      if (this.state === 'downloading') {
        this.dot.classList.add('cls-loading');
        // Checking a stored model also counts as downloading for a moment.
        const loading = progress?.bytesTotal > 0 && !progress.fromCache;
        this._setStatus(loading ? `Downloading ${Math.min(100, Math.round((progress.bytesLoaded / progress.bytesTotal) * 100))}%` : 'Starting');
      } else if (this.state === 'starting' || this.state === 'loading') {
        this.dot.classList.add('cls-loading');
        this._setStatus('Starting');
      } else {
        this._showSource();
      }
    }

    updateSubtitle(msg = {}) {
      if (this.frozen) return this._hold(msg);
      if (!this.visible) this.show({ state: 'running' });

      const committed = String(msg.committed || '');
      const partial = String(msg.partial || '');
      const liveText = `${committed}${partial}`;
      const finalized = String(msg.finalized || '').trim();
      const isFinal = Boolean(msg.isFinal);
      const isSpeech = Boolean(msg.isSpeech);

      if (Number.isFinite(msg.latencyMs)) {
        this._lastLatencyMs = msg.latencyMs;
      }

      this.dot.classList.remove('cls-loading', 'cls-error');
      this.dot.classList.toggle('cls-speech', isSpeech);
      this.errorBanner.textContent = '';

      this.running = true;
      this._showSource();

      if (isFinal) {
        if (finalized) {
          // Finish at the bottom at full opacity; it scrolls smoothly to the top when the next line starts!
          this._setBottomDone(finalized);
        } else if (this._bottomState === 'live') {
          // Empty finalize (e.g. filtered noise blip): clear bottom without disturbing top
          this._clearBottom();
        }
        return;
      }

      if (liveText) {
        this._setBottomLive(liveText);
      } else if (this._bottomState === 'live') {
        this._clearBottom();
      }
      // Note: intentionally NEVER calls reposition() on subtitle updates so text never jumps!
    }

    destroy() {
      this.hide();
      document.removeEventListener('fullscreenchange', this._onFullscreen, true);
      document.removeEventListener('webkitfullscreenchange', this._onFullscreen, true);
      window.removeEventListener('resize', this._onResize);
      window.removeEventListener('scroll', this._onScroll);
      if (this._resizeObserver) this._resizeObserver.disconnect();
      this._stopVideoPoll();
      if (this._rafId) cancelAnimationFrame(this._rafId);
      if (this.host) this.host.remove();
      delete window.__rubiyomiCaptions;
    }
  }

  // ---- the video stands still while a word is read ---------------------------------------------

  let standing = null; // the video paused here, until its card is closed or the viewer takes over
  let resuming = null;
  let swallow = false; // the press that closed the card is not for the player

  // The viewer, or the page, played it or went elsewhere in it: it is theirs again.
  function takenOver(e) {
    letGo({ drop: e.type !== 'play' });
  }
  const TAKEN_OVER = ['play', 'seeking', 'emptied'];

  function letGo({ drop = false } = {}) {
    clearTimeout(resuming);
    for (const type of TAKEN_OVER) standing?.removeEventListener(type, takenOver);
    standing = null;
    controller.freeze(false, { drop });
  }

  function standStill() {
    clearTimeout(resuming);
    if (!standing) {
      if (controller.pauseOnWord === false) return;
      const { video } = controller._findPrimaryVideo() ?? {};
      // A call or another direct stream would go on without its viewer: what is said would be lost.
      if (!video || video.paused || video.ended || video.srcObject) return;
      video.pause();
      if (!video.paused) return;
      standing = video;
    }
    for (const type of TAKEN_OVER) standing.addEventListener(type, takenOver);
    controller.freeze(true);
  }

  function playOn() {
    const video = standing;
    letGo();
    if (video?.isConnected && video.paused) video.play().catch(() => {});
  }

  // Players play and pause on a click on the picture: that click only closes the card. On anything
  // else, such as the play button, it does its work first.
  function onPicture({ clientX: x, clientY: y }, pressed) {
    const v = standing.getBoundingClientRect();
    if (x < v.left || x > v.right || y < v.top || y > v.bottom) return false;
    const r = pressed.getBoundingClientRect();
    const width = Math.min(r.right, v.right) - Math.max(r.left, v.left);
    const height = Math.min(r.bottom, v.bottom) - Math.max(r.top, v.top);
    return width * height > 0.5 * v.width * v.height;
  }

  function cardChanged(open, press) {
    if (open) return standStill();
    if (!standing) return;
    const pressed = press?.composedPath()[0];
    if (press?.button !== 0 || !(pressed instanceof Element)) return playOn();
    if (onPicture(press, pressed)) {
      swallow = true;
      press.stopImmediatePropagation();
      return playOn();
    }
    // It may move the video on its way; that is no reason to leave it paused.
    standing.removeEventListener('seeking', takenOver);
    const after = (e) => {
      if (e.pointerId !== press.pointerId) return;
      for (const type of ['pointerup', 'pointercancel']) window.removeEventListener(type, after, true);
      if (standing) resuming = setTimeout(playOn, 100); // its click has been handled by then
    };
    for (const type of ['pointerup', 'pointercancel']) window.addEventListener(type, after, true);
  }

  window.addEventListener('pointerdown', () => { swallow = false; }, true);
  for (const type of ['mousedown', 'touchstart', 'pointerup', 'mouseup', 'touchend', 'click', 'dblclick']) {
    window.addEventListener(type, (e) => { if (swallow) e.stopImmediatePropagation(); }, true);
  }

  const controller = new LiveSubtitleOverlay();
  window.__rubiyomiCaptions = controller;
  window.__rubiyomiWords?.watchCard(cardChanged);

  // The window follows the page into full screen and back (fullscreen.js). Also after the captions
  // were stopped in full screen, so it is not tied to the overlay.
  const reportFullscreen = (on) => {
    try {
      chrome.runtime.sendMessage({ type: 'PAGE_FULLSCREEN', on }).catch(() => {});
    } catch { /* the extension was reloaded: this copy is no longer connected */ }
  };
  document.addEventListener('fullscreenchange', () => reportFullscreen(Boolean(document.fullscreenElement)), true);
  window.addEventListener('pagehide', () => reportFullscreen(false));

  if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
    chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
      if (!msg || typeof msg.type !== 'string') return false;
      switch (msg.type) {
        case 'OVERLAY_SHOW':
          window.__rubiyomiAheadTap?.setEnabled(true);
          window.__rubiyomiAheadFile?.setEnabled(true);
          controller.show({ state: msg.state, error: msg.error, progress: msg.progress, config: msg.config });
          sendResponse?.({ ok: true });
          return false;
        case 'AHEAD_UPDATE':
          // Words found on the way (offscreen.js), so the line is in colour when it is due.
          // Not for a video with copy protection (subs_cache.js).
          if (window.__rubiyomiSubs?.aheadUpdate(msg) && msg.words) window.__rubiyomiWords?.seed(msg.words, { final: true });
          return false;
        case 'OVERLAY_HIDE':
          window.__rubiyomiSubs?.stop();
          window.__rubiyomiAheadTap?.setEnabled(false);
          window.__rubiyomiAheadFile?.setEnabled(false);
          controller.hide();
          sendResponse?.({ ok: true });
          return false;
        case 'SUBTITLE_UPDATE':
          if (msg.words) window.__rubiyomiWords?.seed(msg.words, { final: Boolean(msg.isFinal) });
          // The subtitle cache stores the line and says whether to show it.
          if (window.__rubiyomiSubs && !window.__rubiyomiSubs.live(msg)) return false;
          controller.updateSubtitle(msg);
          return false;
        case 'STATUS_UPDATE':
          controller.updateStatus(msg);
          return false;
        case 'OVERLAY_LINE': { // the popup shows the line too, [[text, state of the word], ...], and what the bar says
          const line = controller.bottomLine;
          const parts = line.classList.contains('cls-empty') ? [] : [...line.childNodes].map((n) => [n.textContent, n.dataset?.state || null]);
          sendResponse({ parts, label: controller.statusText.textContent, isProtected: Boolean(window.__rubiyomiAheadTap?.isProtected()) });
          return false;
        }
        case 'EXIT_FULLSCREEN':
          if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
          return false;
        default:
          return false;
      }
    });
  }
})();
