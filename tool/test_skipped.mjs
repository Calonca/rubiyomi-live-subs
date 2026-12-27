// Look-ahead must hear pieces short enough that the model skips no quiet voice after a loud one,
// and must end them in the pause between two sentences, not at a gap inside one (ahead.js).
//
//     node tool/test_skipped.mjs        no browser, no model
//
// The stand-in engine writes one line per sentence. Like the real model it leaves out a quiet
// one in a long piece that also holds a loud one.
import assert from 'node:assert/strict';
import { AheadStream } from '../extension/ahead.js';

const RATE = 16000;
const LOUD = 0.3;
const QUIET = 0.01;
const ROOM = 0.001; // the pauses are not silent, but the short gap inside a sentence (at 17 s) is
const SENTENCES = [[1, 5, LOUD], [7, 11, QUIET], [12, 14, LOUD], [15, 25, LOUD], [27, 31, QUIET], [33, 38, LOUD]];
const GAP = [17, 17.1];
const END = 40;
const LONG = 21; // seconds

const pcm = new Int16Array(END * RATE);
for (let i = 0; i < pcm.length; i++) {
  const t = i / RATE;
  const s = SENTENCES.find(([a, b]) => t >= a && t < b);
  pcm[i] = (i % 2 ? 1 : -1) * 32768 * (t >= GAP[0] && t < GAP[1] ? 0 : s ? s[2] : ROOM);
}

const engine = {
  async transcribePiece(x, start) {
    const found = [];
    for (let i = 0; i + 160 <= x.length; i += 160) {
      const level = [LOUD, QUIET].find((l) => Math.abs(Math.abs(x[i]) - l) < 0.001);
      const t = (start + i) / RATE;
      const last = found[found.length - 1];
      if (!level) continue;
      if (last && t - last.end < 0.2) last.end = t + 0.01;
      else found.push({ level, start: t, end: t + 0.01, text: level === LOUD ? 'loud' : 'quiet' });
    }
    const skips = x.length > LONG * RATE && found.some((f) => f.level === LOUD);
    const segments = found.filter((f) => f.level === LOUD || !skips);
    return { segments, tokens: 10 * segments.length };
  },
  async destroy() {},
};

const pieces = new Map();
const a = new AheadStream({ fork: async () => engine, liveBusy: () => false, onUpdate: (u) => pieces.set(u.piece, u) });
for (let s = 0; s < END; s++) a.pushPcm(s, Buffer.from(pcm.buffer, s * RATE * 2, RATE * 2).toString('base64'));
a.pushPcm(1000, Buffer.alloc(3200).toString('base64')); // a jump: what came before it is finished
for (let i = 0; i < 200 && a._stream?.media0 !== 1000; i++) await new Promise((r) => setTimeout(r, 20));
const lines = [...pieces.values()].flatMap((u) => u.lines).map((l) => [Math.round(l.s), Math.round(l.e), l.text]);
await a.destroy();

console.log(lines.map((l) => l.join(' ')).join(', '));
assert.equal(a.lastError, undefined);
assert.deepEqual(lines, SENTENCES.map(([s, e, level]) => [s, e, level === LOUD ? 'loud' : 'quiet']));
console.log('NO SENTENCE SKIPPED OR CUT');
