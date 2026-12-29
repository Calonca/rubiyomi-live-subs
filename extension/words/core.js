// The parts of crates/rubiyomi-words the service worker uses (no word finding: only the
// helpers), loaded the first time a Japanese word needs them.

import init, * as core from '../vendor/words/words_wasm.js';

let ready = null;

export async function words() {
  ready ??= init({ module_or_path: chrome.runtime.getURL('vendor/words/words_wasm_bg.wasm') }).then(() => core);
  return ready;
}
