/**
 * offscreen_page.js — opens the offscreen page (offscreen.html: sound, speech engine, dictionary)
 * when it is needed, and closes it when nothing has used it for a minute. Its process keeps the
 * memory of the engine as long as the page is open, also after Stop.
 *
 * The minute is counted in the offscreen page: Chrome puts the service worker to sleep after 30
 * seconds, and its timers with it. The page tells the service worker, which wakes up for the
 * message and closes the page, unless it is about to use it.
 */
const PATH = 'offscreen.html';
export const IDLE_MS = 60_000;

// ---- in the service worker

let users = 0;
let creating = null;
let closing = null;

export async function hasOffscreenPage() {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ['OFFSCREEN_DOCUMENT'],
    documentUrls: [chrome.runtime.getURL(PATH)],
  });
  return contexts.length > 0;
}

async function create() {
  try {
    await chrome.offscreen.createDocument({
      url: PATH,
      reasons: ['USER_MEDIA', 'AUDIO_PLAYBACK'],
      justification:
        'Capture active tab audio for local WebGPU/WASM live speech recognition while preserving tab audio playback.',
    });
  } catch (err) {
    // Handle race if another call already created the document
    if (!(await hasOffscreenPage())) throw err;
  } finally {
    creating = null;
  }
}

// Chrome lists the page while its scripts still load, and a message sent then is lost. So `creating`
// is what counts, before and after the look at Chrome's list.
async function open() {
  if (!creating && (await hasOffscreenPage()) && !creating) return;
  creating ??= create();
  await creating;
}

// Runs work with the page open; the page is not closed before work is done. With create = false
// the page is not opened for it: null if there is none.
export async function withOffscreenPage(work, create = true) {
  users++;
  try {
    await closing;
    if (create) await open();
    else {
      await creating?.catch(() => {});
      if (!(await hasOffscreenPage())) return null;
    }
    return await work();
  } finally {
    users--;
  }
}

// Not while something uses it. A use that begins now waits, then opens a new page.
export async function closeOffscreenPage() {
  if (users || closing) return;
  closing = chrome.offscreen.closeDocument().catch(() => { /* there is none */ });
  await closing;
  closing = null;
}

// ---- in the offscreen page

// Returns a function that runs a piece of work. tell() is called each time the page has had no
// work for ms, unless busy().
export function whenIdle({ ms = IDLE_MS, busy, tell }) {
  let running = 0;
  let timer = null;
  const wait = () => {
    clearTimeout(timer);
    if (running) return;
    timer = setTimeout(() => {
      if (!busy()) tell();
      wait();
    }, ms);
  };
  wait();
  return async (work) => {
    running++;
    clearTimeout(timer);
    try {
      return await work();
    } finally {
      running--;
      wait();
    }
  };
}
