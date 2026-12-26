// jiten.moe as the word finder and as the card service: the states of the user's cards
// (synced and saved, and asked again for the words of new captions), grading, adding,
// never-forget and blacklist. Rubiyomi's jiten.rs and grade/jiten.rs, with the network calls
// in JavaScript. jiten.moe support in Rubiyomi was first written by Kevin Hermann.

const BASE = 'https://api.jiten.moe/api/';
export const ORIGIN = 'https://api.jiten.moe/*';
const MINIMUM_GAP = 100; // ms between calls
const LOOKUP = 200; // words asked for in one call
const ASK_AGAIN = 10 * 60 * 1000; // the state of a word is asked for once in this time

const CARDS = 'jitenCards'; // { wordId: [[readingIndex, spelling, state]] }

export const GRADES = [
  { label: 'Again', value: 1 },
  { label: 'Hard', value: 2 },
  { label: 'Good', value: 3 },
  { label: 'Easy', value: 4 },
];
export const ACTIONS = ['Never forget', 'Blacklist'];

// KnownState: 0 New (no card: a new card is Due), 1 Young, 2 Mature, 3 Blacklisted, 4 Due,
// 5 Mastered (its "never forget"), 6 Redundant, 7 Suspended.
const KNOWN_STATES = ['not-in-deck', 'learning', 'known', 'blacklisted', 'due', 'never-forget', 'redundant', 'suspended'];
// A word can have several; the first of these it has is the one to show, as on jiten.moe.
const ORDER = ['suspended', 'blacklisted', 'never-forget', 'due', 'learning', 'known', 'redundant', 'not-in-deck'];

/** The state to show of jiten.moe's list of states for a word, or null for an empty list. */
export function stateOfList(list) {
  if (!Array.isArray(list) || !list.length) return null;
  const states = list.map((v) => KNOWN_STATES[v]);
  return ORDER.find((s) => states.includes(s)) || 'unknown';
}

/**
 * The state of a card: FsrsState 0 New, 1 Learning, 2 Review, 3 Relearning, 4 Blacklisted,
 * 5 Mastered, 6 Suspended. Young and Mature are not told apart here: a card in review is known
 * until its state is asked for.
 */
export function cardState(v, due) {
  if (v === 0 || (v >= 1 && v <= 3 && due)) return 'due';
  return { 1: 'learning', 2: 'known', 3: 'learning', 4: 'blacklisted', 5: 'never-forget', 6: 'suspended' }[v] || 'unknown';
}

// jiten.moe writes its times in UTC, with or without the Z.
const utc = (s) => (typeof s === 'string' ? Date.parse(/(Z|[+-]\d\d:\d\d)$/.test(s) ? s : `${s}Z`) : NaN);

const list = (v) => (Array.isArray(v) ? v : []);
const text = (v) => (typeof v === 'string' ? v : '');

// A reading as jiten.moe writes it, "食[た]べる": all of it in kana, and as it is spelt.
const kana = (ruby) => ruby.replace(/[^\u3041-\u3096\u30a1-\u30fa\u30fc\u309d\u309e[\]]+\[([^\]]+)\]/g, '$1');
const spelt = (ruby) => ruby.replace(/\[[^\]]*\]/g, '');

/** jiten.moe's answer to "reader/parse", as the words the offline finder gives (UTF-16 offsets). */
export function parseAnswer(texts, json) {
  const vocabulary = new Map(list(json?.vocabulary).map((v) => [`${v.wordId}|${v.readingIndex}`, v]));
  return texts.map((t, i) => {
    // jiten.moe counts characters.
    const at = [0];
    for (const c of t) at.push(at[at.length - 1] + c.length);
    const end = at.length - 1;
    const words = [];
    for (const k of list(json?.tokens?.[i])) {
      const { wordId, readingIndex, start, length } = k || {};
      if (![wordId, readingIndex, start, length].every(Number.isInteger) || length <= 0 || start >= end) continue;
      const from = at[start];
      const to = at[Math.min(start + length, end)];
      const v = vocabulary.get(`${wordId}|${readingIndex}`);
      const ruby = text(v?.reading);
      // Punctuation and what isn't a word has no word id: plain text.
      if (!wordId) continue;
      words.push({
        start: from,
        len: to - from,
        spelling: text(v?.spelling) || spelt(ruby) || t.slice(from, to),
        reading: kana(ruby),
        meanings: list(v?.meaningsChunks).map((c) => list(c).filter((m) => typeof m === 'string').join('; ')).filter(Boolean),
        pos: list(v?.partsOfSpeech).filter((p) => typeof p === 'string'),
        jmdict_id: wordId, // jiten.moe's word ids are JMdict's
        reading_index: readingIndex,
      });
    }
    return words.sort((a, b) => a.start - b.start);
  });
}

function apiError(status, body) {
  if (status === 401 || status === 403) return 'jiten.moe refused the access key';
  if (status === 429) return 'jiten.moe asked to slow down';
  let json = null;
  try {
    json = JSON.parse(body);
  } catch {}
  // Problem details, or a bare string.
  return `jiten.moe: ${text(json) || text(json?.title) || text(json?.detail) || text(json?.message) || 'the request failed'}`;
}

/** settings(): { key, held }, held while no words may be sent for their colours. unreachable(name, origin): what to say when a call fails. */
export function createJiten({ settings, unreachable, storage = chrome.storage.local }) {
  let cards = null;
  let last = 0;
  let queue = Promise.resolve();
  let syncing = null;
  const asked = new Map(); // "wordId|readingIndex" -> when its state was last asked for

  // One request at a time, a little apart. A body makes it a POST.
  // `may` is asked right before sending: the user can change back while a request waits.
  function call(path, body, may) {
    const run = queue.then(() => send(path, body, may));
    queue = run.catch(() => {});
    return run;
  }

  async function send(path, body, may) {
    const { key } = await settings();
    if (!key) throw new Error('Enter your jiten.moe access key first');
    for (let retried = false; ; retried = true) {
      const early = last + MINIMUM_GAP - Date.now();
      if (early > 0) await new Promise((r) => setTimeout(r, early));
      if (may && !(await may())) throw new Error('jiten.moe is no longer chosen');
      let res, answer;
      try {
        res = await fetch(BASE + path, {
          method: body === undefined ? 'GET' : 'POST',
          headers: { Authorization: `ApiKey ${key}`, 'Content-Type': 'application/json' },
          body: body === undefined ? undefined : JSON.stringify(body),
        });
        answer = await res.text();
      } catch {
        throw new Error(await unreachable('jiten.moe', ORIGIN));
      } finally {
        last = Date.now();
      }
      if (res.status === 200) {
        if (!answer.trim()) return null;
        try {
          return JSON.parse(answer);
        } catch {
          throw new Error("jiten.moe: the answer wasn't JSON");
        }
      }
      // A spent budget asks for up to a minute: not waited for.
      const wait = Number(res.headers.get('Retry-After')) || 2;
      if (res.status !== 429 || retried || wait > 10) throw new Error(apiError(res.status, answer));
      await new Promise((r) => setTimeout(r, Math.max(1, wait) * 1000));
    }
  }

  const held = () => (cards ??= storage.get(CARDS).then((got) => got[CARDS] || {}));

  // The exact reading when the parser said it, else the spelling, else the first of the entry.
  function inCards(map, word) {
    const of = word.jmdict_id == null ? null : map[word.jmdict_id];
    return of?.find((c) => c[0] === word.reading_index) ?? of?.find((c) => c[1] === word.spelling) ?? of?.[0] ?? null;
  }

  function put(map, id, index, spelling, state) {
    const of = (map[id] ??= []);
    const card = of.find((c) => c[0] === index);
    if (card) card[2] = state;
    else of.push([index, spelling, state]);
  }

  /** The state of each word's card, from what is held here; jiten.moe is not asked. */
  async function states(words) {
    const map = await held();
    return words.map((w) => (w.jmdict_id == null ? null : inCards(map, w)?.[2] ?? 'not-in-deck'));
  }

  /** Whether jiten.moe takes the key, without spending the parsing budget. */
  async function check() {
    await call('reader/ping', {});
    return 'jiten.moe takes the key.';
  }

  async function syncNow(progress) {
    progress(0, 1);
    const { key } = await settings();
    const all = list(await call('user/vocabulary/cards'));
    const now = Date.now();
    const map = {};
    let count = 0;
    for (const c of all) {
      if (!Number.isInteger(c?.wordId) || !Number.isInteger(c.readingIndex) || !Number.isInteger(c.state)) continue;
      put(map, c.wordId, c.readingIndex, text(c.wordText), cardState(c.state, utc(c.due) <= now));
      count++;
    }
    if ((await settings()).key !== key) throw new Error('The key changed during the sync');
    cards = Promise.resolve(map);
    asked.clear();
    await storage.set({ [CARDS]: map });
    return { cards: count };
  }

  function sync(progress = () => {}) {
    syncing ??= syncNow(progress).finally(() => (syncing = null));
    return syncing;
  }

  /**
   * Asks for the states of these words, those not asked for lately. All of them, not only the
   * synced cards: a blacklisted or never-forget word may not be a card the sync lists.
   */
  async function refresh(words) {
    const now = Date.now();
    const want = new Map();
    for (const w of words) {
      if (w.jmdict_id == null) continue;
      const index = w.reading_index ?? inCards(await held(), w)?.[0] ?? 0;
      const id = `${w.jmdict_id}|${index}`;
      if (now - (asked.get(id) ?? 0) > ASK_AGAIN) want.set(id, [w.jmdict_id, index]);
    }
    const ids = [...want.values()];
    if (!ids.length) return;
    for (let i = 0; i < ids.length; i += LOOKUP) {
      const chunk = ids.slice(i, i + LOOKUP);
      const found = list((await call('reader/lookup-vocabulary', { words: chunk }, async () => !(await settings()).held))?.result);
      const map = await held();
      chunk.forEach(([id, index], j) => {
        asked.set(`${id}|${index}`, now);
        const state = stateOfList(found[j]);
        // A word without a card is not kept: every word heard would be.
        if (state && (state !== 'not-in-deck' || map[id]?.some((c) => c[0] === index))) put(map, id, index, '', state);
      });
    }
    if (asked.size > 20000) asked.clear();
    await storage.set({ [CARDS]: await held() });
  }

  async function forget() {
    cards = Promise.resolve({});
    asked.clear();
    await storage.remove(CARDS);
  }

  /** The words of each text, as jiten.moe splits them. */
  async function parse(texts, may) {
    return parseAnswer(texts, await call('reader/parse', { text: texts }, may));
  }

  // The word's [word id, reading index]: its card's or the parser's, else jiten.moe is asked.
  async function ids(word, sentence) {
    const card = inCards(await held(), word);
    if (card) return [word.jmdict_id, card[0]];
    if (word.jmdict_id != null && word.reading_index != null) return [word.jmdict_id, word.reading_index];
    const from = sentence || word.spelling;
    const found = (await parse([from]))[0];
    const hit = found.find((w) => w.jmdict_id === word.jmdict_id) || found.find((w) => from.slice(w.start, w.start + w.len) === word.spelling);
    if (hit) return [hit.jmdict_id, hit.reading_index];
    const results = list((await call(`vocabulary/search?query=${encodeURIComponent(word.spelling)}&limit=10`))?.results);
    const r = results.find((r) => r?.text === word.spelling && Number.isInteger(r.wordId) && Number.isInteger(r.readingIndex));
    if (!r) throw new Error(`jiten.moe doesn't know ${word.spelling}`);
    return [r.wordId, r.readingIndex];
  }

  // Asks for the card's state again and saves it, so the next colouring keeps it.
  async function done(word, id, index) {
    const v = list(await call(`vocabulary/${id}/${index}/known-state`))[0];
    const state = Number.isInteger(v) ? KNOWN_STATES[v] || 'unknown' : 'not-in-deck';
    const map = await held();
    put(map, id, index, text(word.spelling), state);
    await storage.set({ [CARDS]: map });
    return { state };
  }

  async function grade(word, value, sentence) {
    const [id, index] = await ids(word, sentence);
    await call('srs/review', { wordId: id, readingIndex: index, rating: Math.min(4, Math.max(1, value)) });
    return done(word, id, index);
  }

  // jiten.moe has no decks: a word added is a card.
  async function add(word, sentence) {
    const [id, index] = await ids(word, sentence);
    await call(`user/vocabulary/add/${id}/${index}`, {});
    return done(word, id, index);
  }

  async function act(word, action, sentence) {
    const state = { 'Never forget': 'neverForget-add', Blacklist: 'blacklist-add' }[action];
    if (!state) throw new Error('not available');
    const [id, index] = await ids(word, sentence);
    await call('srs/set-vocabulary-state', { wordId: id, readingIndex: index, state });
    return done(word, id, index);
  }

  /** What the word card shows besides: where to see the word, and why it can't be graded. */
  async function card(word) {
    const link = word.jmdict_id == null ? null : { label: 'Open on jiten.moe', url: `https://jiten.moe/vocabulary/${word.jmdict_id}/${word.reading_index ?? 0}` };
    return { link, why: null };
  }

  return { states, sync, refresh, forget, grade, add, act, card, parse, check };
}
