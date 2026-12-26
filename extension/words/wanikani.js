// WaniKani as the card service: the words it teaches take the colour of their stage, and a
// word that is due can be reviewed from its card. Rubiyomi's wanikani.rs and grade/wanikani.rs,
// with the network calls in JavaScript.

const BASE = 'https://api.wanikani.com/v2/';
export const ORIGIN = 'https://api.wanikani.com/*';
const TYPES = 'vocabulary,kana_vocabulary';
const ASK_AGAIN = 5 * 60 * 1000; // what changed is asked for once in this time

const SAVED = 'wanikaniItems';
// { subjects: { id: { characters, readings, kana, url, hidden } }, subjectsUpdated,
//   assignments: { subjectId: { id, stage, unlocked, started, available, hidden } }, assignmentsUpdated }

const WRONG = 1;
export const GRADES = [
  { label: 'Wrong', value: WRONG },
  // 3, so the button takes the colour of a known word.
  { label: 'Correct', value: 3 },
];
export const ACTIONS = [];

const text = (v) => (typeof v === 'string' ? v : '');
const list = (v) => (Array.isArray(v) ? v : []);
const time = (v) => (typeof v === 'string' && !Number.isNaN(Date.parse(v)) ? Date.parse(v) : null);

export function subject(r) {
  if (!['vocabulary', 'kana_vocabulary'].includes(r?.object) || !Number.isInteger(r.id) || typeof r.data?.characters !== 'string') return null;
  const d = r.data;
  return {
    id: r.id,
    characters: d.characters,
    readings: list(d.readings).filter((x) => x?.accepted_answer !== false && typeof x?.reading === 'string').map((x) => x.reading),
    kana: r.object === 'kana_vocabulary', // has no readings
    url: text(d.document_url),
    hidden: d.hidden_at != null,
  };
}

export function assignment(r) {
  const d = r?.data;
  if (!Number.isInteger(r?.id) || !Number.isInteger(d?.subject_id)) return null;
  return {
    id: r.id,
    subject: d.subject_id,
    stage: Number.isInteger(d.srs_stage) ? d.srs_stage : 0,
    unlocked: time(d.unlocked_at),
    started: time(d.started_at),
    available: time(d.available_at),
    hidden: d.hidden === true,
  };
}

/** The state an assignment gives its word; null for an item WaniKani hides from the user. */
export function stateOf(a, now) {
  if (!a) return 'locked';
  if (a.hidden) return null;
  if (a.unlocked == null) return 'locked';
  if (a.started == null) return 'new';
  if (a.available != null && a.available <= now) return 'due';
  return a.stage <= 4 ? 'learning' : 'known';
}

function inTime(ms) {
  const minutes = Math.ceil(ms / 60000);
  if (minutes < 60) return `in ${minutes} min`;
  if (minutes < 2880) return `in ${Math.floor((minutes + 30) / 60)} h`;
  return `in ${Math.floor((minutes + 720) / 1440)} days`;
}

/** settings(): { token }. unreachable(name, origin): what to say when a call fails. */
export function createWaniKani({ settings, unreachable, storage = chrome.storage.local }) {
  let store = null;
  let index = null; // "spelling|reading" -> subject ids; kana vocabulary as "spelling|*"
  let syncing = null;
  let asked = 0;

  async function send(url, body) {
    const { token } = await settings();
    if (!token) throw new Error('Enter your WaniKani access key first');
    // The token goes to WaniKani only, whatever address an answer names.
    if (!url.startsWith(BASE)) throw new Error('WaniKani: an unexpected address');
    for (let retried = false; ; retried = true) {
      let res, answer;
      try {
        res = await fetch(url, {
          method: body ? 'POST' : 'GET',
          headers: { Authorization: `Bearer ${token}`, 'Wanikani-Revision': '20170710', ...(body ? { 'Content-Type': 'application/json' } : {}) },
          body: body ? JSON.stringify(body) : undefined,
        });
        answer = await res.text();
      } catch {
        throw new Error(await unreachable('WaniKani', ORIGIN));
      }
      let json = null;
      try {
        json = JSON.parse(answer);
      } catch {}
      if (res.ok) {
        if (json && typeof json === 'object') return json;
        throw new Error("WaniKani: the answer wasn't JSON");
      }
      // 60 requests a minute; a sync takes a few dozen at most.
      if (res.status === 429 && !retried) {
        const wait = Math.min(10, Math.max(1, Number(res.headers.get('Retry-After')) || 5));
        await new Promise((r) => setTimeout(r, wait * 1000));
        continue;
      }
      if (res.status === 429) throw new Error('WaniKani asked to slow down');
      if (res.status === 401) throw new Error('WaniKani refused the access key');
      if (res.status === 403) throw new Error("The access key doesn't allow this");
      throw new Error(`WaniKani: ${text(json?.error) || `error ${res.status}`}`);
    }
  }

  // Follows the pages to the end. `updated` is the newest change, for asking only what
  // changed after it next time.
  async function collection(url, parse, progress = () => {}) {
    const out = { items: [], updated: null };
    for (let page = 1; url; page++) {
      const json = await send(url);
      const pages = Math.ceil((json.total_count || 0) / Math.max(1, json.pages?.per_page || 500));
      progress(page, Math.max(pages, page));
      out.updated ??= json.data_updated_at || null;
      out.items.push(...list(json.data).map(parse).filter(Boolean));
      url = json.pages?.next_url || null;
    }
    return out;
  }

  const after = (t) => (t ? `&updated_after=${encodeURIComponent(t)}` : '');

  function held() {
    store ??= storage.get(SAVED).then((got) => got[SAVED] || { subjects: {}, subjectsUpdated: null, assignments: {}, assignmentsUpdated: null });
    return store;
  }

  async function save(s) {
    store = Promise.resolve(s);
    index = null;
    await storage.set({ [SAVED]: s });
  }

  // WaniKani has no JMdict ids, so words are matched by spelling and reading (spelling alone
  // for kana vocabulary).
  function matches(s, word) {
    if (!index) {
      index = new Map();
      for (const x of Object.values(s.subjects)) {
        if (x.hidden) continue;
        // Suffixes are written 〜人; the captions have 人.
        const spelling = x.characters.replace(/^[〜~]+/, '');
        for (const key of x.kana ? [`${spelling}|*`] : x.readings.map((r) => `${spelling}|${r}`)) {
          if (!index.has(key)) index.set(key, []);
          index.get(key).push(x.id);
        }
      }
    }
    const ids = [...(index.get(`${word.spelling}|${word.reading}`) || []), ...(index.get(`${word.spelling}|*`) || [])];
    return [...new Set(ids)].sort((a, b) => a - b);
  }

  /** The state of each word WaniKani teaches, from what was synced; null for the others. */
  async function states(words) {
    const s = await held();
    const now = Date.now();
    return words.map((w) => {
      for (const id of matches(s, w)) {
        const state = stateOf(s.assignments[id], now);
        if (state) return state;
      }
      return null;
    });
  }

  // The one assignment a review would go to, or why there is none.
  function reviewable(s, word, now) {
    const ids = matches(s, word);
    if (!ids.length) return { why: 'Not on WaniKani' };
    if (ids.length > 1) return { why: 'More than one WaniKani item matches' };
    const a = s.assignments[ids[0]];
    if (!a || a.unlocked == null) return { why: 'Locked' };
    if (a.started == null) return { why: 'Lesson not done yet' };
    if (a.available == null) return { why: a.stage >= 9 ? 'Burned' : 'Not in reviews' };
    if (a.available > now) return { why: `Next review ${inTime(a.available - now)}` };
    return { a };
  }

  /** Who the token belongs to. */
  async function check() {
    const d = (await send(`${BASE}user`)).data;
    if (!d) throw new Error('WaniKani: no user in the answer');
    const most = d.subscription?.max_level_granted || 0;
    return `Signed in as ${text(d.username)}, level ${d.level}${most < d.level ? ` (your plan opens levels 1–${most})` : ''}.`;
  }

  // The items change rarely, so after the first sync only the changed ones are asked for; the
  // assignments are read whole, as a reset can take some away.
  async function syncNow(progress) {
    const { token } = await settings();
    const old = await held();
    const subjects = await collection(`${BASE}subjects?types=${TYPES}${after(old.subjectsUpdated)}`, subject, progress);
    const assignments = await collection(`${BASE}assignments?subject_types=${TYPES}`, assignment, progress);
    if ((await settings()).token !== token) throw new Error('The token changed during the sync');
    const s = {
      subjects: { ...old.subjects, ...Object.fromEntries(subjects.items.map((x) => [x.id, x])) },
      subjectsUpdated: subjects.updated || old.subjectsUpdated,
      assignments: Object.fromEntries(assignments.items.map((a) => [a.subject, a])),
      assignmentsUpdated: assignments.updated || old.assignmentsUpdated,
    };
    await save(s);
    asked = Date.now();
    return { cards: assignments.items.length, what: 'WaniKani words' };
  }

  function sync(progress = () => {}) {
    syncing ??= syncNow(progress).finally(() => (syncing = null));
    return syncing;
  }

  /** Asks for the assignments changed since the last time, now and then. */
  async function refresh() {
    const s = await held();
    if (!s.assignmentsUpdated || syncing || Date.now() - asked < ASK_AGAIN) return;
    asked = Date.now();
    const changed = await collection(`${BASE}assignments?subject_types=${TYPES}${after(s.assignmentsUpdated)}`, assignment);
    if (!changed.items.length) return;
    for (const a of changed.items) s.assignments[a.subject] = a;
    s.assignmentsUpdated = changed.updated || s.assignmentsUpdated;
    await save(s);
  }

  async function forget() {
    store = null;
    index = null;
    asked = 0;
    await storage.remove(SAVED);
  }

  async function grade(word, value) {
    const s = await held();
    const { a, why } = reviewable(s, word, Date.now());
    if (!a) throw new Error(why);
    // Wrong is one wrong answer: the reading, or the meaning where there is no reading.
    const wrong = value === WRONG ? 1 : 0;
    const kana = s.subjects[a.subject]?.kana;
    let json;
    try {
      json = await send(`${BASE}reviews`, {
        review: { assignment_id: a.id, incorrect_meaning_answers: kana ? wrong : 0, incorrect_reading_answers: kana ? 0 : wrong },
      });
    } catch (e) {
      if (e.message === "The access key doesn't allow this") throw new Error("This access key can't send reviews. Create a token with reviews:create selected");
      throw e;
    }
    const now = assignment(json.resources_updated?.assignment);
    if (!now) throw new Error('WaniKani: the answer had no assignment');
    s.assignments[now.subject] = now;
    await save(s);
    return { state: stateOf(now, Date.now()) || 'unknown' };
  }

  async function add() {
    throw new Error('WaniKani chooses its own words');
  }

  async function act() {
    throw new Error('not available');
  }

  /** What the word card shows besides: where to see the word, and why it can't be graded. */
  async function card(word) {
    const s = await held();
    const url = s.subjects[matches(s, word)[0]]?.url;
    // Only a link to WaniKani itself is ever shown.
    const link = url?.startsWith('https://www.wanikani.com/') ? { label: 'Open on WaniKani', url } : null;
    return { link, why: reviewable(s, word, Date.now()).why || null };
  }

  return { states, sync, refresh, forget, grade, add, act, card, check };
}
