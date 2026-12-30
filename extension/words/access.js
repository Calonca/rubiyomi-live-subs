// The websites and programs that Chrome lets the extension contact only after the user has allowed it:
// asked for in the popup, when a flashcard app is first used.

export const ORIGINS = {
  jpdb: 'https://jpdb.io/*',
  jiten: 'https://api.jiten.moe/*',
  wanikani: 'https://api.wanikani.com/*',
};
export const ANKI_URL = 'http://127.0.0.1:8765';
export const ANKI_ORIGINS = ['http://127.0.0.1/*', 'http://localhost/*'];

/** What Chrome has to allow for AnkiConnect at `url`; null for an address on another computer. */
export function ankiOrigin(url) {
  const { protocol, hostname } = URL.canParse(url || ANKI_URL) ? new URL(url || ANKI_URL) : {};
  if (protocol === 'https:') return null;
  const origin = `http://${hostname}/*`;
  if (protocol === 'http:' && ANKI_ORIGINS.includes(origin)) return origin;
  throw new Error('The address of Anki on another computer has to start with https://. With http:// it can only be 127.0.0.1 or localhost');
}

/** Whether Chrome lets the extension contact `origin`. */
export const allowed = (origin) => !origin || chrome.permissions.contains({ origins: [origin] }).catch(() => true);

export const notAllowed = (name) => `Chrome needs your permission to contact ${name}. Open the popup, then go to Words and flashcards.`;

/** What to say when `name` did not answer. */
export const unreachable = async (name, origin, otherwise = `${name} can't be reached`) => ((await allowed(origin)) ? otherwise : notAllowed(name));
