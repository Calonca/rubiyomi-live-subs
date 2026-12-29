// jpdb.io as the card service: which cards the user's decks hold and their states (synced
// and saved), grading, adding and the never-forget and blacklist lists. Rubiyomi's
// grade/jpdb.rs, with the network calls in JavaScript.

import { ORIGINS, unreachable } from './access.js';

const BASE = 'https://jpdb.io/api/v1/';
const MINIMUM_GAP = 250; // ms between calls, as jpdb.io asks
const LOOKUP = 200; // cards asked for in one call

const DECKS = 'jpdbDecks'; // { vid: [[sid, spelling, reading, state]] }
const SPECIAL = ['never-forget', 'blacklist'];

const STATES = ['not-in-deck', 'new', 'learning', 'known', 'never-forget', 'due', 'failed', 'suspended', 'blacklisted', 'redundant', 'locked', 'unknown'];
// jpdb.io gives a word several states; the first of these it has is the one to show.
const ORDER = ['blacklisted', 'never-forget', 'failed', 'due', 'learning', 'known', 'locked', 'redundant', 'suspended', 'new', 'not-in-deck'];

export const GRADES = [
  { label: 'Nothing', value: 1, wire: 'nothing' },
  { label: 'Something', value: 2, wire: 'something' },
  { label: 'Hard', value: 3, wire: 'hard' },
  { label: 'Okay', value: 4, wire: 'okay' },
  { label: 'Easy', value: 5, wire: 'easy' },
];
export const ACTIONS = ['Never forget', 'Blacklist'];

export function primaryOf(states) {
  if (!Array.isArray(states) || !states.length) return 'not-in-deck';
  const known = states.map((s) => (STATES.includes(s) ? s : 'unknown'));
  return ORDER.find((want) => known.includes(want)) || 'unknown';
}

const text = (v) => (typeof v === 'string' ? v : '');
const deckId = (deck) => (/^\d+$/.test(String(deck).trim()) ? Number(deck) : String(deck).trim());

/** settings(): { key, deck: { id, name } | null }. */
export function createJpdb({ settings, storage = chrome.storage.local }) {
  let cards = null;
  let last = null;
  let queue = Promise.resolve();
  let syncing = null;

  async function key() {
    const { key } = await settings();
    if (!key) throw new Error('Enter your jpdb.io access key first');
    return key;
  }

  // One request at a time, a little apart, as jpdb.io asks.
  function post(path, body) {
    const run = queue.then(() => send(path, body));
    queue = run.catch(() => {});
    return run;
  }

  async function send(path, body) {
    const bearer = await key();
    let retried = false;
    for (;;) {
      if (last != null && Date.now() - last < MINIMUM_GAP) await new Promise((r) => setTimeout(r, MINIMUM_GAP - (Date.now() - last)));
      let res, answer;
      try {
        res = await fetch(BASE + path, {
          method: 'POST',
          headers: { Authorization: `Bearer ${bearer}`, 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        answer = await res.text();
      } catch {
        throw new Error(await unreachable('jpdb.io', ORIGINS.jpdb));
      } finally {
        last = Date.now();
      }
      if (res.status === 200) {
        try {
          return JSON.parse(answer);
        } catch {
          throw new Error("jpdb.io: the answer wasn't JSON");
        }
      }
      if (res.status !== 429 || retried) {
        let json = null;
        try {
          json = JSON.parse(answer);
        } catch {}
        if (res.status === 401 || res.status === 403 || json?.error === 'bad_key') throw new Error('jpdb.io refused the access key');
        if (res.status === 429) throw new Error('jpdb.io asked to slow down');
        throw new Error(`jpdb.io: ${text(json?.error_message) || text(json?.error) || 'the request failed'}`);
      }
      retried = true;
      await new Promise((r) => setTimeout(r, Math.min(10, Math.max(1, Number(res.headers.get('Retry-After')) || 2)) * 1000));
    }
  }

  const held = () => (cards ??= storage.get(DECKS).then((got) => got[DECKS] || {}));

  function inDecks(map, word) {
    const list = word.jmdict_id == null ? null : map[word.jmdict_id];
    return list?.find((card) => card[1] === word.spelling) ?? list?.[0] ?? null;
  }

  function put(map, vid, card) {
    const list = (map[vid] ??= []);
    const at = list.findIndex((c) => c[0] === card[0]);
    if (at < 0) list.push(card);
    else list[at] = card;
  }

  /** The state of each word's card, from what was synced; jpdb.io is not asked. */
  async function states(words) {
    const map = await held();
    return words.map((w) => (w.jmdict_id == null ? null : inDecks(map, w)?.[3] ?? 'not-in-deck'));
  }

  async function decks() {
    const json = await post('list-user-decks', { fields: ['id', 'name'] });
    return (Array.isArray(json.decks) ? json.decks : []).filter((r) => Array.isArray(r) && r.length >= 2).map((r) => ({ id: String(r[0]), name: String(r[1]) }));
  }

  async function syncNow(progress) {
    const ids = [...(await decks()).map((d) => d.id), ...SPECIAL];
    let done = 1;
    let total = 1 + ids.length;
    const pairs = new Map();
    for (const id of ids) {
      progress(done++, total);
      const json = await post('deck/list-vocabulary', { id: deckId(id), fetch_occurences: false });
      for (const r of Array.isArray(json.vocabulary) ? json.vocabulary : []) {
        if (Array.isArray(r) && Number.isInteger(r[0]) && Number.isInteger(r[1])) pairs.set(`${r[0]}|${r[1]}`, [r[0], r[1]]);
      }
    }
    const all = [...pairs.values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    total += Math.ceil(all.length / LOOKUP);
    const map = {};
    for (let i = 0; i < all.length; i += LOOKUP) {
      progress(done++, total);
      const chunk = all.slice(i, i + LOOKUP);
      const json = await post('lookup-vocabulary', { list: chunk, fields: ['spelling', 'reading', 'card_state'] });
      chunk.forEach(([vid, sid], j) => {
        const row = json.vocabulary_info?.[j];
        (map[vid] ??= []).push(Array.isArray(row) ? [sid, text(row[0]), text(row[1]), primaryOf(row[2])] : [sid, '', '', 'unknown']);
      });
    }
    cards = Promise.resolve(map);
    await storage.set({ [DECKS]: map });
    return { cards: all.length };
  }

  function sync(progress = () => {}) {
    syncing ??= syncNow(progress).finally(() => (syncing = null));
    return syncing;
  }

  async function forget() {
    cards = Promise.resolve({});
    await storage.remove(DECKS);
  }

  // The word's ids: its card's when a deck holds it, else jpdb.io is asked for the sentence.
  async function ids(word, sentence) {
    const card = inDecks(await held(), word);
    if (card) return [word.jmdict_id, card[0]];
    const json = await post('parse', {
      text: sentence || word.spelling,
      token_fields: ['vocabulary_index'],
      vocabulary_fields: ['vid', 'sid', 'spelling', 'reading', 'card_state'],
    });
    const found = (Array.isArray(json.vocabulary) ? json.vocabulary : []).filter((r) => Array.isArray(r) && Number.isInteger(r[0]) && Number.isInteger(r[1]));
    const hit =
      (word.jmdict_id != null && found.find((r) => r[0] === word.jmdict_id)) ||
      found.find((r) => r[2] === word.spelling) ||
      found.find((r) => word.reading && r[3] === word.reading);
    if (!hit) throw new Error(`jpdb.io doesn't know ${word.spelling}`);
    return [hit[0], hit[1]];
  }

  // Asks for the card's state again and saves it, so the next colouring keeps it.
  async function done(word, vid, sid) {
    const json = await post('lookup-vocabulary', { list: [[vid, sid]], fields: ['spelling', 'reading', 'card_state'] });
    const row = json.vocabulary_info?.[0];
    const state = Array.isArray(row) ? primaryOf(row[2]) : 'not-in-deck';
    const map = await held();
    const old = map[vid]?.find((c) => c[0] === sid);
    put(map, vid, old ? [sid, old[1], old[2], state] : [sid, text(word.spelling), text(word.reading), state]);
    await storage.set({ [DECKS]: map });
    return { state, jmdict_id: vid };
  }

  async function grade(word, value, sentence) {
    const g = GRADES.find((g) => g.value === value) || GRADES[GRADES.length - 1];
    const [vid, sid] = await ids(word, sentence);
    await post('review', { vid, sid, grade: g.wire });
    return done(word, vid, sid);
  }

  async function addTo(deck, word, sentence) {
    const [vid, sid] = await ids(word, sentence);
    await post('deck/add-vocabulary', { id: deckId(deck), vocabulary: [[vid, sid]], occurences: [1] });
    if (sentence && !SPECIAL.includes(deck)) await post('set-card-sentence', { vid, sid, sentence });
    return done(word, vid, sid);
  }

  async function add(word, sentence) {
    const { deck } = await settings();
    if (!deck?.id) throw new Error('Choose a jpdb.io deck in the settings first');
    return addTo(deck.id, word, sentence);
  }

  async function act(word, action, sentence) {
    const deck = { 'Never forget': 'never-forget', Blacklist: 'blacklist' }[action];
    if (!deck) throw new Error('not available');
    return addTo(deck, word, sentence);
  }

  return { states, sync, forget, grade, add, act, decks };
}
