/**
 * fullscreen.js — full screen of the captured tab.
 *
 * While a tab is captured, even only its sound, Chrome shows a page's full screen inside the tab
 * and leaves the window as it is (FullscreenController::MaybeToggleFullscreenWithinTab), so a
 * player would only fill the browser window. Here the window follows the page: full screen when
 * the page is (content.js reports it), and back as it was when the page leaves it.
 */

const KEY = 'fullscreenWindow'; // { tabId, windowId, before, entered }; kept while the worker sleeps

const held = async () => (await chrome.storage.session.get(KEY))[KEY];
let turn = Promise.resolve();
// One at a time: F pressed twice must not mix entering and leaving.
const inTurn = (fn) => (turn = turn.then(fn).catch(() => {})); // the tab or window may be gone

async function putBack({ windowId, before }) {
  await chrome.storage.session.remove(KEY);
  const { state } = await chrome.windows.get(windowId);
  if (state === 'fullscreen') await chrome.windows.update(windowId, { state: before });
}

/** The page of `tab` went to full screen (`on`) or left it. */
export function pageFullscreen(tab, on) {
  return inTurn(async () => {
    const h = await held();
    if (!on) {
      if (h?.tabId === tab.id) await putBack(h);
      return;
    }
    const captured = (await chrome.tabCapture.getCapturedTabs()).some((t) => t.tabId === tab.id && t.status === 'active');
    if (h || !captured) return; // not captured: Chrome does it all
    const { windowId } = await chrome.tabs.get(tab.id);
    const { state } = await chrome.windows.get(windowId);
    if (state === 'fullscreen') return; // it was before, and stays
    const now = { tabId: tab.id, windowId, before: state };
    await chrome.storage.session.set({ [KEY]: now });
    await chrome.windows.update(windowId, { state: 'fullscreen' });
    // Already there, or later: then onBoundsChanged says so.
    if ((await chrome.windows.get(windowId)).state === 'fullscreen') await chrome.storage.session.set({ [KEY]: { ...now, entered: true } });
  });
}

// As without capture, the page leaves full screen when its tab is no longer the one shown…
chrome.tabs.onActivated.addListener(({ tabId, windowId }) => inTurn(async () => {
  const h = await held();
  if (h?.windowId !== windowId || h.tabId === tabId) return;
  chrome.tabs.sendMessage(h.tabId, { type: 'EXIT_FULLSCREEN' }).catch(() => {});
  await putBack(h);
}));

chrome.tabs.onRemoved.addListener((tabId) => inTurn(async () => {
  const h = await held();
  if (h?.tabId === tabId) await putBack(h);
}));

// …and when the user takes the window out of it (F11, the window manager).
chrome.windows.onBoundsChanged.addListener(({ id }) => inTurn(async () => {
  const h = await held();
  if (h?.windowId !== id) return;
  const { state } = await chrome.windows.get(id); // now: the event can be older than our own change
  if (state === 'fullscreen') {
    await chrome.storage.session.set({ [KEY]: { ...h, entered: true } });
  } else if (h.entered) {
    await chrome.storage.session.remove(KEY);
    chrome.tabs.sendMessage(h.tabId, { type: 'EXIT_FULLSCREEN' }).catch(() => {});
  }
}));
