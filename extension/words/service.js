// The words of Japanese captions, in the service worker: they are found in the offscreen document,
// on this computer. Here they get the states of their cards (Anki, jpdb.io, WaniKani or jiten.moe),
// and the word card does with them what the user asks. Other languages never get here, except short
// lines of only kanji on "Automatic" (japanese.js), and nothing is sent for those.

import '../japanese.js';
import { createJpdb, GRADES as JPDB_GRADES, ACTIONS as JPDB_ACTIONS } from './jpdb.js';
import { createAnki, ankiCall, GRADES as ANKI_GRADES, ACTIONS as ANKI_ACTIONS } from './anki.js';
import { createWaniKani, GRADES as WANIKANI_GRADES, ACTIONS as WANIKANI_ACTIONS } from './wanikani.js';
import { createJiten, GRADES as JITEN_GRADES, ACTIONS as JITEN_ACTIONS } from './jiten.js';

const { sure, chosen } = globalThis.__rubiyomiJapanese;

export const SETTINGS_KEY = 'wordsSettings';

export const DEFAULT_SETTINGS = Object.freeze({
  cards: 'none', // none | anki | jpdb | wanikani | jiten
  // The service the user agreed to send words to, in the popup.
  agreed: { cards: null },
  jpdbKey: '',
  jpdbDeck: null, // { id, name }
  jitenKey: '',
  wanikaniToken: '',
  anki: { url: '', key: '', deck: '', noteType: '', wordField: '', readingField: '', meaningField: '', sentenceField: '' },
});

// The settings. `cardsHeld` says that nothing may go to the card service yet, as the user has not
// agreed. Everything here that sends asks for the settings first, so this is the only place that decides.
// Kept in memory: every caption line needs them (dropped when the settings change).
let settingsMemo = null;
export async function wordSettings() {
  settingsMemo ??= chrome.storage.local.get(SETTINGS_KEY).then((r) => {
    const got = r[SETTINGS_KEY] || {};
    const s = { ...DEFAULT_SETTINGS, ...got, anki: { ...DEFAULT_SETTINGS.anki, ...(got.anki || {}) } };
    s.cardsHeld = ['jpdb', 'jiten'].includes(s.cards) && got.agreed?.cards !== s.cards;
    return s;
  }, (e) => { settingsMemo = null; throw e; });
  const s = await settingsMemo;
  return { ...s, anki: { ...s.anki } };
}
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === 'local' && changes[SETTINGS_KEY]) settingsMemo = null;
});

// Whether the page of a tab has found copy protection (ahead_tap.js): true, 'maybe' for a
// player in a frame, false, or null when it has not said yet. Asked every time, as another page may
// have been loaded into the tab.
async function copyProtected(tab) {
  if (tab == null) return null;
  const reply = await chrome.tabs.sendMessage(tab, { type: 'COPY_PROTECTION' }).catch(() => null);
  return reply?.isProtected ?? null;
}

// The settings for what the subtitles of a tab send by themselves. Unless its page has said that
// there is no copy protection, jiten.moe is not asked for the colours of the words. What the user
// clicks goes by wordSettings().
async function settingsFor(tab) {
  const s = await wordSettings();
  if (s.cards === 'jiten' && (await copyProtected(tab)) !== false) s.cardsHeld = true;
  return s;
}

/**
 * A caption message on its way to the page of `tab`, with its words (`msg.words`, text -> words):
 * their card states go on them here.
 */
export async function stampWords(msg, { lang, tab, send }) {
  if (!msg.words) return msg;
  try {
    const spoken = await lang();
    const g = grader(await wordSettings());
    if (g) {
      await stampStates(g, Object.values(msg.words).flat());
      const certain = Object.entries(msg.words).filter(([t]) => sure(t, spoken));
      if (msg.type === 'AHEAD_UPDATE' || msg.isFinal) freshen(certain.flatMap(([, words]) => words), { tab, send });
    }
  } catch { /* the words go without colours */ }
  return msg;
}

async function stampStates(g, words) {
  const states = await g.service.states(words);
  words.forEach((w, i) => (w.state = states[i]));
}

// jiten.moe and WaniKani are asked now and then for fresh states of the words heard, a batch at
// a time; the words whose state changed get their new colour on the page (`words-states`).
const FRESHEN_GAP_MS = 5000;
const FRESHEN_PAUSE_MS = 60000; // after a failure
// `pending`: key -> { word, page: { tab, send } }
const fresh = { words: new Map(), pending: new Map(), running: false, last: 0 };

function freshen(words, page) {
  for (const w of words) {
    const key = `${w.spelling}|${w.reading}`;
    fresh.words.delete(key);
    fresh.words.set(key, w);
    fresh.pending.set(key, { word: w, page });
  }
  while (fresh.words.size > 1000) fresh.words.delete(fresh.words.keys().next().value);
  void runFreshen();
}

async function runFreshen() {
  if (fresh.running) return;
  fresh.running = true;
  try {
    while (fresh.pending.size) {
      const wait = fresh.last + FRESHEN_GAP_MS - Date.now();
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      // The words of one tab at a time: what may be sent can differ.
      const page = fresh.pending.values().next().value?.page;
      if (!page) break;
      const words = [];
      for (const [key, p] of fresh.pending) {
        if (p.page.tab !== page.tab) continue;
        words.push(p.word);
        fresh.pending.delete(key);
      }
      const s = await settingsFor(page.tab);
      const g = grader(s);
      if (!g?.service.refresh || s.cardsHeld) continue;
      const may = async () => {
        const now = await settingsFor(page.tab);
        return now.cards === s.cards && !now.cardsHeld;
      };
      fresh.last = Date.now();
      try {
        await g.service.refresh(words, may);
      } catch {
        // The states held stay; a failed sync is what the popup tells about.
        if (await may()) fresh.last += FRESHEN_PAUSE_MS;
      }
      const heard = [...fresh.words];
      const states = await g.service.states(heard.map(([, w]) => w));
      const changed = {};
      heard.forEach(([key, w], i) => {
        if (states[i] && states[i] !== w.state) changed[key] = w.state = states[i];
      });
      if (Object.keys(changed).length) page.send({ type: 'words-states', states: changed });
    }
  } catch { /* the colours stay as they are */ } finally {
    fresh.running = false;
  }
}

const jpdb = createJpdb({
  settings: async () => {
    const s = await wordSettings();
    return { key: String(s.jpdbKey || '').trim(), deck: s.jpdbDeck?.id ? s.jpdbDeck : null };
  },
});
const anki = createAnki({ settings: async () => (await wordSettings()).anki });

// The hosts of these two are optional permissions, given when the user saves the key.
async function unreachable(name, origin) {
  const allowed = await chrome.permissions.contains({ origins: [origin] }).catch(() => true);
  return allowed ? `${name} can't be reached` : `Chrome wasn't allowed to reach ${name}: press Save next to its key in the popup`;
}
const jiten = createJiten({ settings: async () => ({ key: String((await wordSettings()).jitenKey || '').trim() }), unreachable });
const wanikani = createWaniKani({ settings: async () => ({ token: String((await wordSettings()).wanikaniToken || '').trim() }), unreachable });
chrome.permissions.onAdded.addListener(() => void syncCards(true));

function grader(s) {
  if (s.cards === 'anki') return { name: 'Anki', service: anki, grades: ANKI_GRADES, actions: ANKI_ACTIONS, deck: s.anki.deck || null };
  if (s.cards === 'jpdb') return { name: 'jpdb.io', service: jpdb, grades: JPDB_GRADES, actions: JPDB_ACTIONS, deck: s.jpdbDeck?.name || null };
  if (s.cards === 'wanikani') return { name: 'WaniKani', service: wanikani, grades: WANIKANI_GRADES, actions: WANIKANI_ACTIONS, deck: null };
  if (s.cards === 'jiten') return { name: 'jiten.moe', service: jiten, grades: JITEN_GRADES, actions: JITEN_ACTIONS, deck: null, add: 'Add as a card' };
  return null;
}

// Whatever the grade, its button takes the colour of the state it leads to.
function gradeState(value, count) {
  const order = count >= 5 ? ['failed', 'due', 'learning', 'known', 'new'] : ['failed', 'learning', 'known', 'new'];
  return order[Math.min(order.length, Math.max(1, value)) - 1];
}

async function syncCards(force) {
  const s = await wordSettings();
  const g = grader(s);
  if (!g || s.cardsHeld) return { ok: true };
  if (!force) {
    const { wordsSynced } = await chrome.storage.session.get('wordsSynced');
    if (wordsSynced === s.cards) return { ok: true };
  }
  await chrome.storage.session.set({ wordsSynced: s.cards, wordsSync: { done: 0, total: 1 } });
  try {
    const r = await g.service.sync((done, total) => void chrome.storage.session.set({ wordsSync: { done, total } }));
    await chrome.storage.session.set({ wordsSync: { at: Date.now(), cards: r.cards, what: r.what || 'cards', note: r.note || null } });
    await recolour();
    return { ok: true, ...r };
  } catch (e) {
    await chrome.storage.session.set({ wordsSync: { error: e.message } });
    return { ok: false, error: e.message };
  }
}

async function recolour() {
  for (const tab of await chrome.tabs.query({})) chrome.tabs.sendMessage(tab.id, { type: 'words-changed' }).catch(() => {});
}

/**
 * msg.type starts with "words-". `offscreen(msg)` sends to the offscreen document (made if
 * needed); `lang()` is the captions' language; `tab` sent the message; `captured` has the captions.
 */
export async function onWords(msg, { offscreen, lang, tab, captured }) {
  try {
    const s = await wordSettings();
    switch (msg.type) {
      case 'words-config': {
        const spoken = await lang();
        const enabled = chosen(spoken);
        if (!enabled) return { ok: true, enabled };
        void syncCards(false);
        const g = grader(s);
        return {
          ok: true,
          enabled,
          lang: spoken,
          grader: g && {
            name: g.name,
            deck: g.deck,
            grades: g.grades.map((b) => ({ label: b.label, value: b.value, state: gradeState(b.value, g.grades.length) })),
            actions: g.actions,
            add: g.add || (g.deck ? `Add to ${g.deck}` : null),
            asks: !!g.service.card, // the card asks (`words-card`) for its link and whether it can be graded
          },
        };
      }
      case 'words-parse': {
        const spoken = await lang();
        if (!chosen(spoken)) return { ok: false, error: 'not Japanese' };
        const reply = await offscreen({ type: 'OFFSCREEN_WORDS_PARSE', texts: msg.texts });
        if (!reply?.ok) throw new Error(reply?.error || 'the word finder did not answer');
        await chrome.storage.session.remove('wordsError');
        const g = grader(s);
        if (g) await stampStates(g, reply.results.flat());
        return { ok: true, results: reply.results };
      }
      case 'words-card': {
        const g = grader(s);
        return { ok: true, ...(g?.service.card ? await g.service.card(msg.word) : {}) };
      }
      case 'words-check': {
        const service = { jiten, wanikani }[msg.service];
        if (!service) throw new Error('unknown service');
        return { ok: true, result: await service.check() };
      }
      case 'words-grade':
      case 'words-add':
      case 'words-act': {
        const g = grader(s);
        if (!g) throw new Error('Choose a flashcard app in the popup first');
        if (s.cardsHeld) throw new Error(`${g.name} needs your OK first. Open the popup, then go to Words and flashcards.`);
        const r =
          msg.type === 'words-grade'
            ? await g.service.grade(msg.word, msg.value, msg.sentence)
            : msg.type === 'words-add'
              ? await g.service.add(msg.word, msg.sentence)
              : await g.service.act(msg.word, msg.action, msg.sentence);
        return { ok: true, ...r };
      }
      case 'words-sync':
        return await syncCards(true);
      case 'words-status': {
        const { wordsSync = null, wordsError = null } = await chrome.storage.session.get(['wordsSync', 'wordsError']);
        const engine = await offscreen({ type: 'OFFSCREEN_WORDS_STATUS' }, false).catch(() => null);
        return { ok: true, sync: wordsSync, error: wordsError, engine: engine?.status || null, isProtected: await copyProtected(captured) };
      }
      case 'words-jpdb-decks':
        return { ok: true, decks: await jpdb.decks() };
      case 'words-anki': {
        // Setup: decks, note types, a note type's fields; the URL and key may not be saved yet.
        const url = msg.url ?? s.anki.url;
        const key = msg.key ?? s.anki.key;
        if (msg.what === 'permission') return { ok: true, result: await ankiCall(url, key, 'requestPermission') };
        if (msg.what === 'decks') return { ok: true, result: await ankiCall(url, key, 'deckNames') };
        if (msg.what === 'noteTypes') return { ok: true, result: await ankiCall(url, key, 'modelNames') };
        if (msg.what === 'fields') return { ok: true, result: await ankiCall(url, key, 'modelFieldNames', { modelName: msg.noteType }) };
        throw new Error('unknown Anki request');
      }
      default:
        return { ok: false, error: 'unknown request' };
    }
  } catch (e) {
    if (msg.type === 'words-parse') await chrome.storage.session.set({ wordsError: e.message }).catch(() => {});
    return { ok: false, error: e.message || String(e) };
  }
}

// Another service, account, deck or note type: the saved cards may not hold any more.
chrome.storage.onChanged.addListener(async (changes, area) => {
  if (area !== 'local' || !changes[SETTINGS_KEY]) return;
  const a = changes[SETTINGS_KEY].oldValue || {};
  const b = changes[SETTINGS_KEY].newValue || {};
  if (a.jpdbKey !== b.jpdbKey) await jpdb.forget();
  if (a.jitenKey !== b.jitenKey) await jiten.forget();
  if (a.wanikaniToken !== b.wanikaniToken) await wanikani.forget();
  fresh.pending.clear();
  fresh.last = 0;
  fresh.words.clear();
  anki.forget();
  const same = (k) => JSON.stringify(a[k] ?? null) === JSON.stringify(b[k] ?? null);
  if (!['cards', 'agreed', 'jpdbKey', 'jitenKey', 'wanikaniToken', 'anki'].every(same)) await chrome.storage.session.remove(['wordsSynced', 'wordsSync']);
  await recolour();
});
