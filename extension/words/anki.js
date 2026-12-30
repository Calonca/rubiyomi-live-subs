// Anki as the card service, through AnkiConnect: the notes of one deck and note type, found
// by the word in their word field; their states; grading, adding and suspending. Rubiyomi's
// grade/anki, with the network calls in JavaScript.

import { ANKI_URL, ankiOrigin, unreachable } from './access.js';
import { words as core } from './core.js';

const SAVED = 'ankiCards'; // { search, wordField, index: { word: noteId }, states: { noteId: state } }

export const GRADES = [
  { label: 'Again', value: 1 },
  { label: 'Hard', value: 2 },
  { label: 'Good', value: 3 },
  { label: 'Easy', value: 4 },
];
export const ACTIONS = ['Suspend'];

// Weakest first, so the strongest claim wins; a note in none of them is known.
const STATE_SEARCHES = [
  ['is:new', 'new'],
  ['is:due', 'due'],
  ['is:learn', 'learning'],
  ['is:suspended', 'suspended'],
];

/** AnkiConnect at `url`, with its key when one is set. */
export async function ankiCall(url, key, action, params = {}) {
  const body = { action, version: 6, params };
  if (key) body.key = key;
  const origin = ankiOrigin(url);
  let res;
  try {
    res = await fetch(url || ANKI_URL, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  } catch {
    throw new Error(await unreachable('Anki', origin, "Anki isn't running, or AnkiConnect isn't installed"));
  }
  if (res.status !== 200) throw new Error(`AnkiConnect answered ${res.status}`);
  let json;
  try {
    json = await res.json();
  } catch {
    throw new Error("AnkiConnect's answer wasn't JSON");
  }
  if (typeof json?.error === 'string') {
    throw new Error(json.error.includes('valid api key') ? 'AnkiConnect refused the key' : `Anki: ${json.error}`);
  }
  return json?.result ?? null;
}

const ids = (v) => (Array.isArray(v) ? v.filter((n) => Number.isInteger(n)) : []);

/** settings(): { url, key, deck, noteType, wordField, readingField, meaningField, sentenceField }. */
export function createAnki({ settings, storage = chrome.storage.local }) {
  let saved = null; // Promise of what the last sync found, or null when it is for another choice

  async function mapping() {
    const m = await settings();
    if (!m.deck || !m.noteType || !m.wordField) throw new Error('Choose an Anki deck, note type and word field in the settings first');
    return m;
  }

  const call = async (action, params) => {
    const m = await settings();
    return ankiCall(m.url, m.key, action, params);
  };

  async function search(m) {
    return (await core()).ankiSearch(m.deck, m.noteType);
  }

  // What the last sync found for this deck, note type and word field, or nothing.
  async function held() {
    saved ??= (async () => {
      const m = await settings();
      const got = (await storage.get(SAVED))[SAVED];
      if (!got || !m.deck || got.search !== (await search(m)) || got.wordField !== m.wordField) return null;
      return got;
    })();
    return saved;
  }

  async function searchStates(within) {
    const m = await mapping();
    const base = `${await search(m)} ${within}`.trim();
    const states = {};
    for (const n of ids(await call('findNotes', { query: base }))) states[n] = 'known';
    for (const [query, state] of STATE_SEARCHES) {
      for (const n of ids(await call('findNotes', { query: `${base} ${query}` }))) states[n] = state;
    }
    return states;
  }

  function noteOf(got, word) {
    return got.index[word.spelling] ?? (word.reading ? got.index[word.reading] : undefined) ?? null;
  }

  async function sync(progress = () => {}) {
    const m = await mapping();
    const { ankiPlain } = await core();
    progress(0, 1);
    const all = ids(await call('findNotes', { query: await search(m) }));
    const fields = (await call('modelFieldNames', { modelName: m.noteType })) || [];
    if (!fields.includes(m.wordField)) throw new Error(`The note type has no field ${m.wordField}`);
    const index = {};
    for (let i = 0; i < all.length; i += 500) {
      progress(i / 500 + 1, Math.ceil(all.length / 500) + 2);
      for (const note of (await call('notesInfo', { notes: all.slice(i, i + 500) })) || []) {
        const value = note?.fields?.[m.wordField]?.value;
        if (typeof value !== 'string') continue;
        const w = ankiPlain(value);
        if (w && !(w in index)) index[w] = note.noteId;
      }
    }
    const states = await searchStates('');
    const got = { search: await search(m), wordField: m.wordField, index, states };
    await storage.set({ [SAVED]: got });
    saved = Promise.resolve(got);
    return {
      cards: Object.keys(index).length,
      note: Object.keys(index).length
        ? null
        : `No cards of note type ${m.noteType} in deck ${m.deck}, so there's nothing to grade yet: choose the note type your cards there use, or add words.`,
    };
  }

  /** The state of each word's card, from the last sync; nothing before one. */
  async function states(words) {
    const got = await held();
    return words.map((w) => {
      if (!got || w.jmdict_id == null) return null;
      const n = noteOf(got, w);
      return n == null ? 'not-in-deck' : got.states[n] ?? 'not-in-deck';
    });
  }

  async function remember(word, note, state) {
    const got = (await held()) || { search: await search(await mapping()), wordField: (await settings()).wordField, index: {}, states: {} };
    if (word) got.index[word.spelling] ??= note;
    got.states[note] = state;
    await storage.set({ [SAVED]: got });
    saved = Promise.resolve(got);
  }

  async function needNote(word) {
    await mapping();
    const got = await held();
    const n = got && noteOf(got, word);
    if (n == null) throw new Error(`${word.spelling} isn't in your Anki deck: add it first`);
    return n;
  }

  async function grade(word, value) {
    const note = await needNote(word);
    const cards = ids(await call('findCards', { query: `nid:${note}` }));
    if (!cards.length) throw new Error('the note has no cards');
    const r = await call('answerCards', { answers: [{ cardId: cards[0], ease: Math.min(4, Math.max(1, value)) }] });
    if (Array.isArray(r) && r[0] === false) throw new Error("Anki didn't take the grade");
    const state = (await searchStates(`nid:${note}`))[note] ?? 'known';
    await remember(null, note, state);
    return { state };
  }

  async function add(word, sentence) {
    const m = await mapping();
    const got = await held();
    if (got && noteOf(got, word) != null) throw new Error(`${word.spelling} is already in your deck`);
    const fields = { [m.wordField]: word.spelling };
    // A field chosen twice keeps what went into it first, so the word is never overwritten.
    const put = (field, value) => {
      if (field && !(field in fields)) fields[field] = value;
    };
    put(m.readingField, word.reading || '');
    put(m.meaningField, (word.meanings || []).slice(0, 5).join('<br>'));
    if (sentence) put(m.sentenceField, (await core()).ankiSentence(sentence, word.spelling));
    const id = await call('addNote', {
      note: { deckName: m.deck, modelName: m.noteType, fields, tags: ['rubiyomi'], options: { allowDuplicate: false } },
    });
    if (!Number.isInteger(id)) throw new Error("Anki didn't add the note");
    await remember(word, id, 'new');
    return { state: 'new' };
  }

  async function act(word, action) {
    if (action !== 'Suspend') throw new Error('not available');
    const note = await needNote(word);
    const cards = ids(await call('findCards', { query: `nid:${note}` }));
    await call('suspend', { cards });
    await remember(null, note, 'suspended');
    return { state: 'suspended' };
  }

  function forget() {
    saved = null;
  }

  return { states, sync, grade, add, act, forget };
}
