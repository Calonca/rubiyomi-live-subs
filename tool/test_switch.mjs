// Look-ahead on "Automatic" must not lose the sentences in another language: the model writes only
// one of the languages in a piece, so what it leaves out is heard once more on its own (ahead.js).
//
//     node tool/test_switch.mjs        no browser, no model
//
// The stand-in engine writes only the sentences in the first language of what it hears. On music it
// writes a word or two. The level of the sound says what it is.
import assert from 'node:assert/strict';
import { AheadStream } from '../extension/ahead.js';

const RATE = 16000;
const KINDS = {
  ja: { level: 0.3, text: '日本語の文です', tokens: 12, voice: 1 },
  en: { level: 0.2, text: 'an English sentence', tokens: 12, voice: 1 },
  quiet: { level: 0.1, language: 'ja', text: '静かな文です', tokens: 12, voice: 1, left: true }, // left out next to others, in their language
  babble: { level: 0.05, language: 'en', text: 'a voice in a crowd', tokens: 12, voice: 0.9, left: true },
  song: { level: 0.02, language: 'en', text: 'Oh', tokens: 2, voice: 1, left: true },
};

function engine(log, lang) {
  return {
    config: { lang },
    async transcribePiece(x, start, cuts, { minVoice = 0, language = false } = {}) {
      const found = [];
      for (let i = 0; i + 160 <= x.length; i += 160) {
        const kind = Object.keys(KINDS).find((k) => Math.abs(Math.abs(x[i]) - KINDS[k].level) < 0.001);
        const t = (start + i) / RATE;
        const last = found[found.length - 1];
        if (!kind) continue;
        if (last && t - last.end < 0.2) last.end = t + 0.01;
        else found.push({ kind, start: t, end: t + 0.01, text: KINDS[kind].text });
      }
      const nothing = { segments: [], tokens: 0, language: null };
      if (!found.length || Math.max(...found.map((f) => KINDS[f.kind].voice)) < minVoice) return nothing;
      log.push([Math.round(start / RATE), Math.round((start + x.length) / RATE)]);
      const languageOf = (f) => KINDS[f.kind].language || f.kind;
      const first = found.find((f) => !KINDS[f.kind].left) || found[0];
      const written = found.filter((f) => f === first || (languageOf(f) === languageOf(first) && !KINDS[f.kind].left));
      return { segments: written, tokens: written.reduce((n, f) => n + KINDS[f.kind].tokens, 0), language: language ? languageOf(first) : null };
    },
    async destroy() {},
  };
}

// `parts`: [kind, seconds]; between them and at the ends it is almost silent.
async function hear(parts, lang) {
  const pcm = [new Float32Array(RATE).fill(0.0001)];
  const said = [];
  let at = 1;
  for (const [kind, s] of parts) {
    pcm.push(new Float32Array(s * RATE).fill(KINDS[kind].level), new Float32Array(0.5 * RATE).fill(0.0001));
    said.push([kind, at, at + s]);
    at += s + 0.5;
  }
  const all = Int16Array.from(pcm.flatMap((p) => [...p]), (x) => Math.round(x * 32768));
  const pieces = new Map();
  const log = [];
  const a = new AheadStream({ fork: async () => engine(log, lang), liveBusy: () => false, onUpdate: (u) => pieces.set(u.piece, u) });
  a.pushPcm(0, Buffer.from(all.buffer).toString('base64'));
  a.pushPcm(1000, Buffer.alloc(3200).toString('base64')); // a jump: what came before it is finished
  for (let i = 0; i < 200 && a._stream?.media0 !== 1000; i++) await new Promise((r) => setTimeout(r, 20));
  const lines = [...pieces.values()].flatMap((u) => u.lines).sort((x, y) => x.s - y.s).map((l) => l.text);
  assert.equal(a.lastError, undefined);
  await a.destroy();
  return { lines, said, log };
}
const texts = (...kinds) => kinds.map((k) => KINDS[k].text);

for (const [parts, want] of [
  [[['ja', 4], ['en', 5], ['ja', 5]], ['ja', 'en', 'ja']],
  [[['en', 4], ['ja', 5], ['en', 5]], ['en', 'ja', 'en']],
  [[['ja', 6], ['en', 2], ['ja', 6]], ['ja', 'en', 'ja']],
  [[['ja', 4], ['quiet', 4], ['ja', 4]], ['ja', 'ja']], // the same language: as before
  [[['ja', 4], ['babble', 4], ['ja', 4]], ['ja', 'ja']],
  [[['ja', 4], ['song', 4], ['ja', 4]], ['ja', 'ja']],
]) {
  const { lines } = await hear(parts, 'auto');
  assert.deepEqual(lines, texts(...want), parts.map((p) => p[0]).join(' '));
}
const chosen = await hear([['ja', 4], ['en', 5], ['ja', 5]], 'ja');
assert.deepEqual(chosen.lines, texts('ja', 'ja'), 'only with the language on Automatic');
assert.equal(chosen.log.length, 1);
console.log('NO LANGUAGE LEFT OUT');
