// popup_words.js — the words screen: the dictionary, the flashcard app, their keys, and the
// user's agreement before a subtitle leaves the computer. words/service.js holds everything back
// until `agreed` names the service chosen, so nothing here can send by mistake.

import { ask, show } from './popup.js';

const KEY = 'wordsSettings';
const $ = (id) => document.getElementById(id);

const DEFAULTS = {
  parse: 'offline',
  cards: 'none',
  agreed: { parse: null, cards: null },
  jpdbKey: '',
  jpdbDeck: null,
  jitenKey: '',
  wanikaniToken: '',
  anki: { url: '', key: '', deck: '', noteType: '', wordField: '', readingField: '', meaningField: '', sentenceField: '' },
};
const NAMES = { none: 'None', anki: 'Anki', jpdb: 'jpdb.io', wanikani: 'WaniKani', jiten: 'jiten.moe' };
// Chrome asks the user for access to jiten.moe and WaniKani when the key is saved, and the
// access goes when the key is removed.
const KEYED = {
  jpdb: { setting: 'jpdbKey' },
  jiten: { setting: 'jitenKey', origins: ['https://api.jiten.moe/*'] },
  wanikani: { setting: 'wanikaniToken', origins: ['https://api.wanikani.com/*'] },
};
const DOTS = '••••••••';

let settings = structuredClone(DEFAULTS);
let ankiAnswers = true; // false: show the address and key

async function load() {
  const got = (await chrome.storage.local.get(KEY))[KEY] || {};
  settings = { ...DEFAULTS, ...got, agreed: { ...DEFAULTS.agreed, ...got.agreed }, anki: { ...DEFAULTS.anki, ...got.anki } };
}

async function save(partial) {
  settings = { ...settings, ...partial, agreed: { ...settings.agreed, ...partial.agreed }, anki: { ...settings.anki, ...partial.anki } };
  render();
  await chrome.storage.local.set({ [KEY]: settings });
}

function showError(message) {
  $('wordsError').textContent = message || '';
  $('wordsError').hidden = !message;
}

// ---- the agreement -----------------------------------------------------------------------------

/** What still waits for the user's agreement: 'parse' (the dictionary), 'cards', or null. */
function waiting() {
  if (settings.parse !== 'offline' && settings.agreed.parse !== settings.parse) return 'parse';
  if (['jpdb', 'jiten'].includes(settings.cards) && settings.agreed.cards !== settings.cards) return 'cards';
  return null;
}

function renderConsent(what) {
  const name = NAMES[settings[what]];
  const [title, text, no] = what === 'parse'
    ? [`Subtitle lines will be sent to ${name}`, `${name} finds the words in them. Every Japanese line is sent while subtitles run, including lines prepared in advance. The sound is never sent.`, 'Use the built-in dictionary']
    : settings.cards === 'jiten'
      ? [`Words from your subtitles will be sent to ${name}`, 'This is how they get their colours. When you grade, add, or mark a word, its subtitle line can also be sent.', "Don't use a flashcard app"]
      : [`Words you grade, add or mark will be sent to ${name}`, 'The subtitle line of the word can also be sent.', "Don't use a flashcard app"];
  $('consentTitle').textContent = title;
  $('consentText').textContent = text;
  $('consentNo').textContent = no;
}

// ---- keys --------------------------------------------------------------------------------------

function keyField(place, service, label) {
  place.hidden = !service;
  if (place.dataset.service !== (service || '')) {
    place.dataset.service = service || '';
    place.replaceChildren();
    if (service) {
      const field = document.createElement('label');
      field.className = 'field';
      field.innerHTML = '<span></span><span class="keyed"><input type="password" spellcheck="false" placeholder="From your account settings"><button type="button" class="mini"></button></span>';
      const note = document.createElement('p');
      note.className = 'small note';
      const input = field.querySelector('input');
      const button = field.querySelector('button');
      const show = () => {
        const saved = settings[KEYED[service].setting];
        if (document.activeElement !== input && !input.value) input.value = saved ? DOTS : '';
        button.textContent = input.value === DOTS ? 'Remove' : 'Save';
      };
      input.addEventListener('focus', () => { if (input.value === DOTS) input.value = ''; button.textContent = 'Save'; });
      input.addEventListener('blur', () => setTimeout(show, 150)); // after a click on the button
      button.addEventListener('click', (e) => {
        e.preventDefault();
        void saveKey(service, button.textContent === 'Remove' ? '' : input.value.trim(), input, note).then(show);
      });
      place.append(field, note);
      if (service === 'wanikani') {
        const help = document.createElement('p');
        help.className = 'small';
        help.innerHTML = 'Create a <a href="https://www.wanikani.com/settings/personal_access_tokens" target="_blank" rel="noopener">personal access token</a> with reviews:create selected. Only your reviews are sent, not subtitle lines.';
        place.append(help);
      }
      show();
    }
  }
  if (service) place.querySelector('.field > span').textContent = label;
}

async function saveKey(service, key, input, note) {
  const { setting, origins } = KEYED[service];
  const removing = !key && button(input) === 'Remove';
  if (!key && !removing) {
    note.textContent = 'Enter your access key.';
    return;
  }
  // Asked first, while the click counts, and saved without waiting: Chrome's question can close
  // the popup. The service worker syncs once access is given.
  const access = !origins ? Promise.resolve(true) : key ? chrome.permissions.request({ origins }) : chrome.permissions.remove({ origins });
  input.value = '';
  input.blur();
  const saved = save({ [setting]: key, ...(service === 'jpdb' ? { jpdbDeck: null } : {}) });
  const allowed = await access.catch(() => false);
  await saved;
  note.textContent = '';
  if (!key) return;
  if (!allowed) {
    note.textContent = `Chrome did not get your permission to contact ${NAMES[service]}. Save the key again and allow it.`;
    return;
  }
  note.textContent = `Checking the key with ${NAMES[service]}`;
  const r = service === 'jpdb' ? await jpdbDecks() : await ask({ type: 'words-check', service });
  note.textContent = r.ok ? (service === 'wanikani' ? r.result : 'The key works.') : r.error;
}
const button = (input) => input.nextElementSibling.textContent;

async function jpdbDecks() {
  const r = await ask({ type: 'words-jpdb-decks' });
  if (r.ok) fill($('jpdbDeckSelect'), r.decks, settings.jpdbDeck?.id, 'Choose a deck');
  return r;
}

// ---- the form ----------------------------------------------------------------------------------

function fill(select, values, chosen, empty) {
  select.replaceChildren(new Option(empty, ''));
  for (const v of values) select.append(typeof v === 'string' ? new Option(v, v) : new Option(v.name, v.id));
  if (chosen && ![...select.options].some((o) => o.value === chosen)) select.append(new Option(chosen, chosen));
  select.value = chosen || '';
}

function render() {
  const what = waiting();
  const { parse, cards } = settings;
  $('wordsValue').textContent = what ? 'Needs your OK' : NAMES[cards];
  $('wordsValue').className = what ? 'live' : '';
  $('consent').hidden = !what;
  $('wordsForm').hidden = Boolean(what);
  if (what) renderConsent(what);

  $('parseSelect').value = parse;
  $('cardsSelect').value = cards;
  keyField($('cardsKey'), KEYED[cards] ? cards : null, 'Access key');
  keyField($('parseKey'), parse !== 'offline' && parse !== cards ? parse : null, KEYED[cards] ? `Access key for ${NAMES[parse]}` : 'Access key');
  $('jpdbDeckRow').hidden = cards !== 'jpdb' || !settings.jpdbKey;
  $('ankiConnection').hidden = cards !== 'anki' || ankiAnswers;
  $('ankiFields').hidden = cards !== 'anki' || !ankiAnswers;
  $('syncBtn').hidden = cards === 'none' || (cards === 'anki' && !ankiAnswers);
}

/** Asks the service chosen for what its lists show. */
async function connect() {
  showError('');
  if (waiting()) return;
  if (settings.cards === 'jpdb' && settings.jpdbKey) {
    const r = await jpdbDecks();
    if (!r.ok) showError(r.error);
  }
  if (settings.cards === 'anki') await ankiConnect();
}

const ANKI = [
  ['ankiWordField', 'wordField', 'Choose a field'],
  ['ankiReadingField', 'readingField', 'None'],
  ['ankiMeaningField', 'meaningField', 'None'],
  ['ankiSentenceField', 'sentenceField', 'None'],
];
const anki = (what, extra = {}) => ask({ type: 'words-anki', what, url: $('ankiUrlInput').value.trim(), key: $('ankiKeyInput').value.trim(), ...extra });

function fillAnki(decks, types) {
  fill($('ankiDeckSelect'), decks, settings.anki.deck, 'Choose a deck');
  fill($('ankiNoteSelect'), types, settings.anki.noteType, 'Choose a type');
}

async function ankiConnect() {
  const answers = async () => {
    const allowed = await anki('permission');
    return allowed.ok ? Promise.all([anki('decks'), anki('noteTypes')]) : [allowed];
  };
  const [decks, types] = await answers();
  const failed = [decks, types].find((r) => r && !r.ok);
  ankiAnswers = !failed;
  render();
  if (failed) return showError(failed.error);
  const typed = { url: $('ankiUrlInput').value.trim(), key: $('ankiKeyInput').value.trim() };
  if (typed.url !== settings.anki.url || typed.key !== settings.anki.key) await save({ anki: typed });
  fillAnki(decks.result || [], types.result || []);
  await ankiFields();
}

async function ankiFields() {
  let fields = [];
  if (settings.anki.noteType) {
    const r = await anki('fields', { noteType: settings.anki.noteType });
    if (!r.ok) return showError(r.error);
    fields = r.result || [];
    // Unset roles are guessed from the field names, as Rubiyomi does.
    if (!settings.anki.wordField) {
      const { words } = await import('./words/core.js');
      const roles = (await words()).ankiGuessRoles(JSON.stringify(fields));
      await save({ anki: Object.fromEntries(ANKI.map(([, key], i) => [key, roles[i] || ''])) });
    }
  }
  for (const [id, key, empty] of ANKI) fill($(id), fields, settings.anki[key], empty);
}

async function status() {
  const r = await ask({ type: 'words-status' });
  if (!r.ok) return;
  $('protectedNote').hidden = !r.isProtected;
  $('protectedNote').textContent = `${r.isProtected === 'maybe' ? 'This page embeds a player that may be copy-protected' : 'This video is copy-protected'}, so its subtitles are looked up on this computer.`;
  const e = r.engine;
  $('dictStatus').textContent = e?.state === 'ready'
    ? `Built-in dictionary: JMdict of ${e.version?.jmdict_date || 'unknown date'}, IPADIC ${e.version?.ipadic || ''}`
    : e?.state === 'error'
      ? `Built-in dictionary: ${e.error}`
      : 'The built-in dictionary is unpacked when Japanese subtitles start. It uses 95 MB.';
  const s = r.sync;
  const busy = Boolean(s && !s.error && !s.at);
  $('syncBtn').firstElementChild.textContent = busy ? `Updating, ${s.done} of ${s.total}` : 'Update word colours';
  $('syncBtn').disabled = busy;
  $('syncState').hidden = !s?.at;
  if (s?.at) $('syncState').textContent = `${s.cards.toLocaleString('en')} ${s.what || 'cards'}, updated at ${new Date(s.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
  if (!waiting() && ankiAnswers) showError(r.error || (settings.cards !== 'none' && (s?.error || s?.note)) || '');
}

async function start() {
  await load();
  $('ankiUrlInput').value = settings.anki.url;
  $('ankiKeyInput').value = settings.anki.key;
  fillAnki([], []);
  for (const [id, key, empty] of ANKI) fill($(id), [], settings.anki[key], empty);
  render();

  $('toWords').addEventListener('click', () => { show('words'); void connect(); void status(); });
  // Another choice takes the agreement for the one before back.
  $('parseSelect').addEventListener('change', () => save({ parse: $('parseSelect').value, agreed: { parse: null } }));
  $('cardsSelect').addEventListener('change', async () => {
    ankiAnswers = true;
    await save({ cards: $('cardsSelect').value, agreed: { cards: null } });
    await connect();
  });
  $('consentYes').addEventListener('click', async () => {
    const what = waiting();
    await save({ agreed: { [what]: settings[what] } });
    await connect();
  });
  $('consentNo').addEventListener('click', () => save(waiting() === 'parse' ? { parse: 'offline', agreed: { parse: null } } : { cards: 'none', agreed: { cards: null } }));

  $('jpdbDeckSelect').addEventListener('change', () => {
    const o = $('jpdbDeckSelect').selectedOptions[0];
    void save({ jpdbDeck: o?.value ? { id: o.value, name: o.textContent } : null });
  });
  $('ankiConnect').addEventListener('click', () => { showError(''); void ankiConnect(); });
  $('ankiDeckSelect').addEventListener('change', () => save({ anki: { deck: $('ankiDeckSelect').value } }));
  $('ankiNoteSelect').addEventListener('change', async () => {
    await save({ anki: { noteType: $('ankiNoteSelect').value, wordField: '', readingField: '', meaningField: '', sentenceField: '' } });
    await ankiFields();
  });
  for (const [id, key] of ANKI) $(id).addEventListener('change', () => save({ anki: { [key]: $(id).value } }));
  $('syncBtn').addEventListener('click', async () => {
    $('syncBtn').disabled = true;
    await ask({ type: 'words-sync' });
    await status();
  });
  void status();
  setInterval(status, 1500);
}

void start();
