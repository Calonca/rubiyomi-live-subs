// words_ui.js — the words of Japanese captions: coloured by the state of their card, and on a
// click Rubiyomi's word card (crates/app/src/reader/popup.rs): the word with its
// reading, its state and kind, its meanings; on its other face Copy, a link to the service, Add,
// the service's own actions and the grades. Runs beside content.js, which hands it each
// caption line. For other languages it only writes the text.
(() => {
  if (window.__rubiyomiWords) return;

  const { LETTERS, judge } = globalThis.__rubiyomiJapanese;
  const PRESSES = ['pointerdown', 'pointerup', 'mousedown', 'mouseup', 'click', 'dblclick'];
  const STRETCH_BELOW = 480;
  const MAX_WIDTH = 300;
  const MAX_HEIGHT_FRACTION = 0.4;
  const GAP = 8;

  // ---------------------------------------------------------------------------
  // Words in a line
  // ---------------------------------------------------------------------------

  // Which pieces of a text belong to which word: [{ from, to, word }] sorted, a word ending
  // where the next starts.
  function cuts(text, words) {
    const out = [];
    words.forEach((w, i) => {
      const from = w.start;
      const to = Math.min(from + w.len, i + 1 < words.length ? words[i + 1].start : Infinity, text.length);
      if (to > from) out.push({ from, to, word: w });
    });
    return out;
  }

  // The words of a text still good for the text that took its place: those wholly in what the
  // two start with alike. A sentence being heard grows at its end, so these keep their colours
  // until the new text's own words come.
  function reuse(words, old, text) {
    let same = 0;
    while (same < old.length && same < text.length && old[same] === text[same]) same++;
    return words.filter((w) => w.start + w.len <= same);
  }

  const keyOf = (w) => `${w.spelling}|${w.reading}`;
  const plain = ({ spelling, reading, meanings, jmdict_id }) => ({ spelling, reading, meanings, jmdict_id });

  let config = null; // Promise of { enabled, grader }
  let stopped = false;
  let generation = 0;
  const isJapanese = judge();
  const cache = new Map(); // text -> words, for finished lines
  const fresh = new Map(); // text -> words that came with the caption (lines being heard too)
  const graded = new Map(); // key -> state after a grade or an add here
  const lines = new Map(); // element -> { text, live, words, pieces, asking, asked }
  const spans = new WeakMap(); // span -> { word, line }

  const stateOf = (w) => graded.get(keyOf(w)) ?? w.state ?? null;

  async function send(message) {
    try {
      return (await chrome.runtime.sendMessage(message)) ?? { ok: false, error: 'no answer' };
    } catch (e) {
      if (!chrome.runtime?.id) stop();
      return { ok: false, error: e.message };
    }
  }

  function stop() {
    stopped = true;
    close();
  }

  function settings() {
    config ??= send({ type: 'words-config' }).then((r) => {
      if (!r.ok) config = null;
      return r.ok ? r : { enabled: false };
    });
    return config;
  }

  const alike = (a, b) => a.text === b.text && a.state === b.state && (a.word ? !!b.word && keyOf(a.word) === keyOf(b.word) && String(a.word.inflection || '') === String(b.word.inflection || '') : !b.word);

  // The line in pieces: its words and the plain text between them. A piece that stays as it
  // is keeps its element, so a press on a word is not lost when the sentence grows after it.
  function draw(el, line) {
    const { text, words } = line;
    const want = [];
    let at = 0;
    for (const { from, to, word } of cuts(text, words)) {
      if (from > at) want.push({ text: text.slice(at, from), word: null, state: null });
      want.push({ text: text.slice(from, to), word, state: stateOf(word) });
      at = to;
    }
    if (at < text.length) want.push({ text: text.slice(at), word: null, state: null });
    const have = line.pieces;
    // The element may have been written to by someone else.
    if (have.some((p) => p.node.parentNode !== el) || el.childNodes.length !== have.length) {
      el.replaceChildren();
      have.length = 0;
    }
    let same = 0;
    while (same < want.length && same < have.length && alike(want[same], have[same])) same++;
    for (const piece of have.splice(same)) piece.node.remove();
    for (const piece of want.slice(same)) {
      if (piece.word) {
        const span = document.createElement('span');
        span.className = 'rw-word';
        span.textContent = piece.text;
        if (piece.state) span.dataset.state = piece.state;
        spans.set(span, { word: piece.word, el });
        piece.node = span;
      } else piece.node = document.createTextNode(piece.text);
      el.append(piece.node);
      have.push(piece);
    }
  }

  /** Shows `text` in the caption line `el`; `live` while the sentence is still being heard. */
  function setLine(el, text, { live = false } = {}) {
    text = String(text || '');
    let line = lines.get(el);
    if (!line) lines.set(el, (line = { text: '', live, words: [], pieces: [], asking: false, asked: null }));
    const known = cache.get(text) ?? fresh.get(text);
    const words = known ?? reuse(line.words, line.text, text);
    Object.assign(line, { text, live, words, japanese: isJapanese(text, 'auto') });
    if (known) line.asked = text;
    draw(el, line);
    void ask(el, line);
  }

  // A finished line's words are kept; the sentence being heard changes about ten times a
  // second, so its words are asked for one text at a time, the latest when the answer before
  // is back.
  async function ask(el, line) {
    if (stopped || !LETTERS.test(line.text) || line.asking || line.asked === line.text || cache.has(line.text) || fresh.has(line.text)) return;
    const cfg = await settings();
    if (!cfg.enabled || (cfg.lang === 'auto' && !line.japanese)) return;
    const text = line.text;
    line.asking = true;
    const asked = generation;
    const reply = await send({ type: 'words-parse', texts: [text] });
    line.asking = false;
    if (asked !== generation) return;
    line.asked = text;
    const words = reply.ok ? reply.results?.[0] : null;
    if (words && !line.live) cache.set(text, words);
    if (cache.size > 300) cache.delete(cache.keys().next().value);
    if (lines.get(el) !== line) return;
    // An answer for a text already replaced holds only for what the two share.
    if (words) line.words = line.text === text ? words : reuse(words, text, line.text);
    draw(el, line);
    if (line.text !== text) void ask(el, line);
  }

  // The language, service or deck changed: everything is asked again.
  function reset() {
    generation++;
    config = null;
    cache.clear();
    fresh.clear();
    graded.clear();
    close();
    for (const [el, line] of lines) {
      Object.assign(line, { words: [], asked: null, asking: false });
      if (!el.isConnected) {
        lines.delete(el);
        continue;
      }
      draw(el, line);
      void ask(el, line);
    }
  }

  // ---------------------------------------------------------------------------
  // The card
  // ---------------------------------------------------------------------------

  const CSS = `
    :host {
      --surface: #302921; --ink: #ede0d4; --faint: #d3c4b4; --outline: #4f4539; --primary: #f6bc6f;
      --known: #69c67a; --never-forget: #4db6ac; --learning: #e7b95a; --due: #ef9a55; --failed: #e06c6c;
      --new: #6ba8e8; --not-in-deck: #8a93a3; --locked: #9b8ec4; --redundant: #7f8896; --suspended: #6d737d;
      --blacklisted: #585e68;
    }
    @media (prefers-color-scheme: light) {
      :host {
        --surface: #f3e6da; --ink: #211b13; --faint: #4f4539; --outline: #d3c4b4; --primary: #805611;
        --known: #2e7d32; --never-forget: #00695c; --learning: #9a6a00; --due: #b35309; --failed: #c62828;
        --new: #1565c0; --not-in-deck: #6b7280; --locked: #5e35b1; --redundant: #78909c; --suspended: #90a4ae;
        --blacklisted: #b0bec5;
      }
    }
    [data-state] { --c: var(--faint); }
    [data-state="known"] { --c: var(--known); }
    [data-state="never-forget"] { --c: var(--never-forget); }
    [data-state="learning"] { --c: var(--learning); }
    [data-state="due"] { --c: var(--due); }
    [data-state="failed"] { --c: var(--failed); }
    [data-state="new"] { --c: var(--new); }
    [data-state="not-in-deck"] { --c: var(--not-in-deck); }
    [data-state="locked"] { --c: var(--locked); }
    [data-state="redundant"] { --c: var(--redundant); }
    [data-state="suspended"] { --c: var(--suspended); }
    [data-state="blacklisted"] { --c: var(--blacklisted); }
    * { box-sizing: border-box; }
    .card {
      position: absolute; display: flex; flex-direction: column; pointer-events: auto;
      padding: 8px 8px 8px 14px; border-radius: 12px; overflow: hidden;
      background: var(--surface); color: var(--ink);
      box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.3), 0 2px 4px -2px rgb(0 0 0 / 0.3);
      font: 14px/1.4 system-ui, "Noto Sans CJK JP", "Noto Sans JP", "Hiragino Sans", "Yu Gothic UI", sans-serif;
      text-align: left; user-select: text;
      color-scheme: dark; scrollbar-color: color-mix(in srgb, var(--faint) 55%, transparent) transparent;
    }
    @media (prefers-color-scheme: light) { .card { color-scheme: light; } }
    .head { display: flex; align-items: flex-start; }
    .spelt { flex: 1; min-width: 0; display: flex; flex-wrap: wrap; align-items: flex-end; }
    .spelt.plain { display: block; }
    .part { display: flex; flex-direction: column; align-items: center; }
    .over { height: 18px; font-size: 13px; line-height: 18px; color: var(--faint); user-select: none; white-space: nowrap; }
    .big { font-size: 30px; line-height: 1.25; }
    button, a { font: inherit; color: inherit; background: none; border: 0; padding: 0; margin: 0; text-decoration: none; cursor: pointer; user-select: none; }
    button:disabled { cursor: default; }
    svg { fill: currentColor; flex: none; }
    .flip { flex: none; width: 32px; height: 32px; margin: -4px -4px 0 0; display: flex; align-items: center; justify-content: center; color: var(--faint); border-radius: 50%; }
    .chips { display: flex; flex-wrap: wrap; padding-top: 4px; }
    .chip { padding: 2px 6px; margin: 0 4px 4px 0; border-radius: 100px; font-size: 10px; color: var(--faint); background: color-mix(in srgb, var(--outline) 60%, transparent); }
    .chip[data-state] { color: var(--c); background: color-mix(in srgb, var(--c) 16%, transparent); border: 1px solid color-mix(in srgb, var(--c) 50%, transparent); }
    .chain { flex: none; font-size: 12px; color: var(--faint); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .busy { flex: none; height: 2px; margin: 8px 0; background: var(--primary); }
    .message { font-size: 12px; padding-top: 4px; color: var(--faint); }
    .scroll { flex-shrink: 1; min-height: 0; overflow-y: auto; margin-top: 8px; padding-right: 6px; }
    .meaning { display: flex; padding-bottom: 4px; }
    .number { flex: none; width: 20px; font-size: 13px; color: var(--faint); }
    .gloss { flex: 1; font-size: 14px; line-height: 19.6px; }
    .none { font-size: 13px; color: var(--faint); }
    .on { font-size: 11px; padding-top: 6px; color: var(--faint); }
    .tile { width: 100%; height: 32px; padding: 0 4px; display: flex; align-items: center; gap: 6px; border-radius: 6px; font-size: 13px; text-align: left; }
    .tile:disabled { color: var(--faint); }
    .flip:hover, .tile:not(:disabled):hover { background: color-mix(in srgb, var(--ink) 8%, transparent); }
    .grades { flex: none; display: flex; gap: 4px; margin-top: 8px; }
    .grade { flex: 1; min-width: 0; height: 34px; border-radius: 4px; font-size: 12px; color: var(--c); background: color-mix(in srgb, var(--c) 14%, transparent); border: 1px solid color-mix(in srgb, var(--c) 45%, transparent); }
    .grade:disabled { color: color-mix(in srgb, var(--c) 50%, transparent); background: color-mix(in srgb, var(--c) 6%, transparent); }
    .grade:not(:disabled):hover { background: color-mix(in srgb, var(--c) 24%, transparent); }
  `;

  // Material icons, as Rubiyomi's card uses them.
  // From Google's Material Icons, Apache License 2.0 (https://github.com/google/material-design-icons):
  // more_horiz, close, open_in_new, add, content_copy, block, pause and all_inclusive.
  const ICONS = {
    more: 'M6 10c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2zm12 0c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2zm-6 0c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2z',
    close: 'M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z',
    open: 'M19 19H5V5h7V3H5c-1.11 0-2 .9-2 2v14c0 1.1.89 2 2 2h14c1.1 0 2-.9 2-2v-7h-2v7zM14 3v2h3.59l-9.83 9.83 1.41 1.41L19 6.41V10h2V3h-7z',
    add: 'M19 13h-6v6h-2v-6H5v-2h6V5h2v6h6v2z',
    copy: 'M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z',
    block: 'M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zM4 12c0-4.42 3.58-8 8-8 1.85 0 3.55.63 4.9 1.69L5.69 16.9C4.63 15.55 4 13.85 4 12zm8 8c-1.85 0-3.55-.63-4.9-1.69L18.31 7.1C19.37 8.45 20 10.15 20 12c0 4.42-3.58 8-8 8z',
    pause: 'M6 19h4V5H6v14zm8-14v14h4V5h-4z',
    forever: 'M18.6 6.62c-1.44 0-2.8.56-3.77 1.53L12 10.66 10.48 12h.01L7.8 14.39c-.64.64-1.49.99-2.4.99-1.87 0-3.39-1.51-3.39-3.38S3.53 8.62 5.4 8.62c.91 0 1.76.35 2.44 1.03l1.13 1 1.51-1.34L9.22 8.2C8.2 7.18 6.84 6.62 5.4 6.62 2.42 6.62 0 9.04 0 12s2.42 5.38 5.4 5.38c1.44 0 2.8-.56 3.77-1.53l2.83-2.5.01.01L13.52 12h-.01l2.69-2.39c.64-.64 1.49-.99 2.4-.99 1.87 0 3.39 1.51 3.39 3.38s-1.52 3.38-3.39 3.38c-.9 0-1.76-.35-2.44-1.03l-1.14-1.01-1.51 1.34 1.27 1.12c1.02 1.01 2.37 1.57 3.82 1.57 2.98 0 5.4-2.41 5.4-5.38s-2.42-5.37-5.4-5.37z',
  };

  const STATE_LABELS = {
    'not-in-deck': 'Not in deck', new: 'New', learning: 'Learning', known: 'Known', 'never-forget': 'Never forget', due: 'Due',
    failed: 'Failed', suspended: 'Suspended', blacklisted: 'Blacklisted', redundant: 'Redundant', locked: 'Locked', unknown: 'Unknown',
  };

  const POS = {
    n: 'noun', 'n-adv': 'noun', 'n-t': 'noun', pn: 'pronoun', v1: 'ichidan verb', 'v1-s': 'ichidan verb',
    vs: 'する verb', 'vs-i': 'する verb', 'vs-s': 'する verb', vk: 'くる verb', vt: 'transitive', vi: 'intransitive',
    'adj-i': 'い-adjective', 'adj-ix': 'い-adjective', 'adj-na': 'な-adjective', 'adj-no': 'の-adjective', 'adj-pn': 'pre-noun adjectival',
    adv: 'adverb', 'adv-to': 'adverb', 'aux-v': 'auxiliary', aux: 'auxiliary', conj: 'conjunction', ctr: 'counter', exp: 'expression',
    int: 'interjection', prt: 'particle', pref: 'prefix', suf: 'suffix',
  };

  function posLabels(tags) {
    const out = [];
    for (const tag of tags || []) {
      const label = Object.hasOwn(POS, tag) ? POS[tag] : tag.startsWith('v5') ? 'godan verb' : null;
      if (label && !out.includes(label)) out.push(label);
    }
    return out.slice(0, 4);
  }

  // Only a word in a deck has a card to grade.
  const hasCard = (state) => !!state && !['not-in-deck', 'locked', 'blacklisted', 'unknown'].includes(state);

  function vocabularyUrl(w) {
    if (w.jmdict_id == null) return null;
    const bytes = new TextEncoder().encode(w.spelling);
    let s = '';
    for (const b of bytes) s += /[A-Za-z0-9\-_.~]/.test(String.fromCharCode(b)) ? String.fromCharCode(b) : '%' + b.toString(16).toUpperCase().padStart(2, '0');
    return `https://jpdb.io/vocabulary/${w.jmdict_id}/${s}`;
  }

  function isKanji(c) {
    const p = c.codePointAt(0);
    return (p >= 0x3400 && p <= 0x4dbf) || (p >= 0x4e00 && p <= 0x9fff) || (p >= 0xf900 && p <= 0xfaff) || (p >= 0x20000 && p <= 0x3134f) || '々〆ヶヵ'.includes(c);
  }

  const toHiragana = (s) => s.replace(/[ァ-ヶ]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0x60));

  // Each kanji run reads as what lies in the reading between the kana around it.
  function align(runs, reading) {
    if (!runs.length) return reading.length ? null : [];
    const [{ kanji, chars }, ...rest] = runs;
    if (!kanji) {
      const kana = [...toHiragana(chars.join(''))];
      if (kana.some((c, i) => reading[i] !== c)) return null;
      return align(rest, reading.slice(kana.length));
    }
    for (let end = rest.length ? 1 : reading.length; end >= 1 && end <= reading.length - (rest.length ? 1 : 0); end++) {
      const tail = align(rest, reading.slice(end));
      if (tail) return [reading.slice(0, end).join(''), ...tail];
    }
    return null;
  }

  function parts(spelling, reading) {
    const runs = [];
    for (const c of spelling) {
      const kanji = isKanji(c);
      const last = runs[runs.length - 1];
      if (last && last.kanji === kanji) last.chars.push(c);
      else runs.push({ kanji, chars: [c] });
    }
    if (!runs.some((r) => r.kanji)) return null;
    const readings = align(runs, [...toHiragana(reading)]);
    if (!readings) return null;
    return runs.map((r) => ({ text: r.chars.join(''), reading: r.kanji ? readings.shift() : null }));
  }

  // Where the card goes: under the line from the word on, or above it when the line is low. Clear
  // of the first of `anchors` that leaves room; the last one is the word.
  function spot(sw, sh, card, anchors) {
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
    const across = (x) => clamp(x, GAP, Math.max(sw - card - GAP, GAP));
    const lowest = sh * (1 - MAX_HEIGHT_FRACTION) - GAP;
    const clearOf = (r) => {
      if (r.y + r.h + GAP < sh * 0.55) return { left: across(r.x), top: r.y + r.h + GAP };
      const bottom = sh - r.y + GAP;
      return bottom <= lowest ? { left: across(r.x), bottom: Math.max(bottom, GAP) } : null;
    };
    const word = anchors.at(-1);
    for (const r of anchors) {
      const place = clearOf(r);
      if (place) return place;
    }
    return { left: across(word.x), bottom: clamp(sh - word.y + GAP, GAP, lowest) };
  }

  function el(tag, className, text) {
    const e = document.createElement(tag);
    if (className) e.className = className;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function icon(name, size) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', size);
    svg.setAttribute('height', size);
    svg.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', ICONS[name]);
    svg.append(path);
    return svg;
  }

  function spelt({ spelling, reading }) {
    const split = parts(spelling, reading || '');
    const box = el('div', split ? 'spelt' : 'spelt plain');
    box.lang = 'ja';
    if (split) {
      for (const part of split) {
        const column = el('span', 'part');
        column.append(el('span', 'over', part.reading || ''), el('span', 'big', part.text));
        box.append(column);
      }
    } else {
      if (reading && reading !== spelling) box.append(el('div', 'over', reading));
      box.append(el('div', 'big', spelling));
    }
    return box;
  }

  function tile(tag, glyph, label, enabled, onPress) {
    const t = el(tag, 'tile');
    t.append(icon(glyph, 18), el('span', '', label));
    if (tag === 'button') {
      t.type = 'button';
      t.disabled = !enabled;
      t.addEventListener('click', onPress);
    }
    return t;
  }

  let card = null;
  let host = null;
  let busy = false;
  let onCard = null; // content.js: a card opened (true) or closed (false, with the press that closed it)

  function open(span) {
    const { word, el: lineEl } = spans.get(span);
    const rect = (r) => ({ x: r.left, y: r.top, w: r.width, h: r.height });
    const w = rect(span.getBoundingClientRect());
    const line = rect(lineEl.getBoundingClientRect());
    const sw = document.documentElement.clientWidth || window.innerWidth;
    const sh = document.documentElement.clientHeight || window.innerHeight;
    const width = Math.min(sw < STRETCH_BELOW ? sw - GAP * 2 : MAX_WIDTH, sw);
    // The bar above the line stays free too, when the card would reach it.
    const bar = lineEl.getRootNode().querySelector('.cls-pill')?.getBoundingClientRect();
    const top = bar && Math.min(w.x, sw - width - GAP) < bar.right ? Math.min(line.y, bar.top) : line.y;
    const from = (y) => ({ x: w.x, y, w: w.w, h: line.y + line.h - y });
    host?.remove();
    card = {
      span,
      word,
      sentence: (lines.get(lineEl)?.text || lineEl.textContent || '').replace(/\s+/g, ' ').trim(),
      state: stateOf(word),
      message: null,
      options: false,
      width,
      maxHeight: sh * MAX_HEIGHT_FRACTION,
      // Clear of the whole line, so it can be read with the card open.
      place: spot(sw, sh, width, [from(top), from(line.y), w]),
    };
    host = el('div', 'rubiyomi-word-card');
    host.style.cssText = 'all: initial !important; position: fixed !important; inset: 0 !important; z-index: 2147483647 !important; pointer-events: none !important;';
    const shadow = host.attachShadow({ mode: 'open' });
    const sheet = new CSSStyleSheet();
    sheet.replaceSync(CSS);
    shadow.adoptedStyleSheets = [sheet];
    card.box = el('div', 'card');
    // No keyboard focus from clicks on the card: the player keeps its keys (F, space...).
    card.box.addEventListener('mousedown', (e) => e.preventDefault());
    shadow.append(card.box);
    // The page below never sees a press on the card.
    for (const type of PRESSES) host.addEventListener(type, (e) => e.stopPropagation());
    const full = document.fullscreenElement;
    (full && !['VIDEO', 'IFRAME'].includes(full.tagName) ? full : document.documentElement).append(host);
    void settings().then(render);
    void askCard();
    onCard?.(true);
  }

  // Where the service shows the word, and whether it can be graded now, from what it holds here.
  async function askCard() {
    const asked = card;
    if (!(await settings()).grader?.asks) return;
    const reply = await send({ type: 'words-card', word: plain(asked.word) });
    if (card !== asked) return;
    card.info = reply.ok ? { link: reply.link, why: reply.why } : { link: null, why: reply.error };
    void render();
  }

  function close(press = null) {
    if (!card) return;
    host?.remove();
    host = null;
    card = null;
    onCard?.(false, press);
  }

  async function render() {
    if (!card) return;
    const cfg = await settings();
    if (!card) return;
    const g = cfg.grader;
    const { word, box, place } = card;
    box.style.width = card.width + 'px';
    box.style.maxHeight = card.maxHeight + 'px';
    box.style.left = place.left + 'px';
    if (place.top !== undefined) box.style.top = place.top + 'px';
    else box.style.bottom = place.bottom + 'px';

    const head = el('div', 'head');
    const flip = el('button', 'flip');
    flip.type = 'button';
    flip.title = card.options ? 'Back' : 'Options';
    flip.setAttribute('aria-label', flip.title);
    flip.append(icon(card.options ? 'close' : 'more', 18));
    flip.addEventListener('click', () => {
      card.options = !card.options;
      card.message = null;
      void render();
    });
    head.append(spelt(word), flip);
    const children = [head];

    if (!card.options) {
      const chips = el('div', 'chips');
      if (card.state) {
        const chip = el('span', 'chip', STATE_LABELS[card.state] || STATE_LABELS.unknown);
        chip.dataset.state = card.state;
        chips.append(chip);
      }
      chips.append(...posLabels(word.pos).map((kind) => el('span', 'chip', kind)));
      children.push(chips);
      // How the word is inflected here, from its dictionary form outwards.
      if (word.inflection?.length) {
        const chain = el('div', 'chain', word.inflection.join(' › '));
        chain.title = chain.textContent;
        children.push(chain);
      }
    }
    if (busy) children.push(el('div', 'busy'));
    if (card.message) children.push(el('div', 'message', card.message));

    const scroll = el('div', 'scroll');
    children.push(scroll);
    if (!card.options) {
      const meanings = word.meanings || [];
      if (!meanings.length) scroll.append(el('div', 'none', 'Not in the dictionary.'));
      meanings.forEach((m, i) => {
        const row = el('div', 'meaning');
        row.append(el('span', 'number', `${i + 1}.`), el('span', 'gloss', m));
        scroll.append(row);
      });
    } else {
      scroll.append(
        tile('button', 'copy', 'Copy', true, () => {
          navigator.clipboard.writeText(word.spelling).then(
            () => ((card.message = 'Copied.'), render()),
            () => ((card.message = "Couldn't copy."), render()),
          );
        }),
      );
      // Without a page of the service's own, jpdb.io still serves as a dictionary to look further in.
      const url = vocabularyUrl(word);
      const page = g?.asks ? card.info?.link : url && { label: 'Open on jpdb.io', url };
      if (page) {
        const link = tile('a', 'open', page.label, true);
        link.href = page.url;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        scroll.append(link);
      }
      if (g && word.jmdict_id != null) {
        scroll.append(el('div', 'on', g.deck ? `${g.name} · deck ${g.deck}` : g.name));
        if (g.add) scroll.append(tile('button', 'add', g.add, !busy, () => act({ type: 'words-add' })));
        for (const a of g.actions) {
          const glyph = a === 'Blacklist' ? 'block' : a === 'Suspend' ? 'pause' : 'forever';
          scroll.append(tile('button', glyph, a, !busy, () => act({ type: 'words-act', action: a })));
        }
        // A service that says why a word can't be graded shows its buttons disabled, with the reason.
        const why = g.asks ? card.info?.why : null;
        if (hasCard(card.state) || (card.state && why)) {
          const grades = el('div', 'grades');
          for (const b of g.grades) {
            const button = el('button', 'grade', b.label);
            button.type = 'button';
            button.dataset.state = b.state;
            button.disabled = busy || !!why || (g.asks && !card.info);
            button.addEventListener('click', () => act({ type: 'words-grade', value: b.value }));
            grades.append(button);
          }
          children.push(grades);
          if (why) children.push(el('div', 'message', why));
        }
      }
    }
    box.replaceChildren(...children);
  }

  // New states of some words (key -> state): wherever they show, they take their new colour.
  function recolour(states) {
    for (const [key, state] of Object.entries(states)) graded.set(key, state);
    for (const [el, line] of lines) if (line.words.some((w) => Object.hasOwn(states, keyOf(w)))) draw(el, line);
    if (card && !busy && Object.hasOwn(states, keyOf(card.word))) {
      card.state = states[keyOf(card.word)];
      void render();
    }
  }

  // A grade, an add or an action. One at a time.
  async function act(request) {
    if (busy || !card) return;
    busy = true;
    const asked = generation;
    const { word, sentence } = card;
    const key = keyOf(word);
    void render();
    const reply = await send({ ...request, word: plain(word), sentence });
    busy = false;
    if (asked !== generation) return;
    if (reply.ok) {
      recolour({ [key]: reply.state });
    }
    if (!card || keyOf(card.word) !== key) return;
    if (reply.ok) {
      card.state = reply.state;
      card.message =
        request.type === 'words-add' ? 'Added.' : request.type === 'words-act' ? `${request.action}: done.` : `Graded ${(await settings()).grader?.grades.find((b) => b.value === request.value)?.label ?? ''}.`;
    } else card.message = reply.error;
    void render();
    void askCard();
  }

  // ---------------------------------------------------------------------------
  // Presses and keys
  // ---------------------------------------------------------------------------

  // A plain click on a word in a caption line opens its card; another click on it, a press
  // elsewhere or Escape puts it away.
  window.addEventListener(
    'pointerdown',
    (e) => {
      if (!host) return;
      const path = e.composedPath();
      if (path.includes(host) || path.some((n) => n instanceof Element && n.classList?.contains('rw-word'))) return;
      close(e);
    },
    true,
  );

  function onWordClick(e) {
    if (stopped || e.button !== 0) return;
    const span = e.composedPath().find((n) => n instanceof Element && n.classList?.contains('rw-word'));
    if (!span || !spans.has(span)) return;
    e.stopPropagation();
    e.preventDefault();
    if (card?.span === span) close();
    else open(span);
  }

  window.addEventListener(
    'keydown',
    (e) => {
      if (e.key !== 'Escape' || !card) return;
      e.stopPropagation();
      close();
    },
    true,
  );
  document.addEventListener('fullscreenchange', () => close());

  chrome.runtime.onMessage.addListener((message) => {
    if (stopped) return;
    if (message?.type === 'words-changed') reset();
    if (message?.type === 'words-states') recolour(message.states);
  });

  /**
   * Words that came with the captions (text -> words), so their lines are drawn in colour at
   * once. `final`: finished lines (kept, and preferred over words found earlier).
   */
  function seed(words, { final = false } = {}) {
    if (stopped || !words) return;
    for (const [text, w] of Object.entries(words)) {
      if (!Array.isArray(w)) continue;
      if (final) cache.set(text, w);
      else if (!cache.has(text)) fresh.set(text, w);
    }
    while (cache.size > 600) cache.delete(cache.keys().next().value);
    while (fresh.size > 200) fresh.delete(fresh.keys().next().value);
  }

  window.__rubiyomiWords = {
    setLine,
    seed,
    reset,
    /** Listens for clicks on the words inside `root` (the captions' shadow root). */
    attach(root) {
      root.addEventListener('click', onWordClick);
    },
    isOpen: () => !!card,
    close: () => close(),
    /** `listener(open, press)`: a card opened (also in the place of another), or was put away. */
    watchCard(listener) {
      onCard = listener;
    },
  };
})();
