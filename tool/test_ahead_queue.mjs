/**
 * Look-ahead must not lose sound when a site's player loads it much faster than it is transcribed.
 *
 *     node tool/test_ahead_queue.mjs
 *
 * Hands 20 minutes of synthetic sound to ahead.js at once, with stand-ins for the decoder and the
 * engine: every piece "hears" one line as long as itself. The lines must cover all 20 minutes.
 * Then the same with a jump of the viewer to 10:00: everything from there on must be covered.
 */
const { AheadStream } = await import(new URL('../extension/ahead.js', import.meta.url));

const RATE = 16000;
const FRAMES = 50;       // per second
const SECONDS = 1200;
globalThis.EncodedAudioChunk = class { constructor(x) { Object.assign(this, x); } };
globalThis.AudioDecoder = class {
  constructor({ output }) { this.output = output; this.state = 'unconfigured'; this.decodeQueueSize = 0; }
  configure() { this.state = 'configured'; }
  close() { this.state = 'closed'; }
  async flush() { while (this.decodeQueueSize) await new Promise((r) => setTimeout(r, 1)); }
  decode(chunk) {
    this.decodeQueueSize++;
    setTimeout(() => {
      this.decodeQueueSize--;
      const n = RATE / FRAMES;
      this.output({ numberOfFrames: n, numberOfChannels: 1, sampleRate: RATE, timestamp: chunk.timestamp, copyTo: (out) => out.fill(0.1), close() {} });
    }, 0);
  }
};

async function run(jumpTo) {
  const engine = {
    hasNeuralDiar: false,
    async transcribePiece(pcm, start) {
      await new Promise((r) => setTimeout(r, 5));
      return { segments: [{ text: String(pcm.length / RATE), start: start / RATE, end: (start + pcm.length) / RATE }], tokens: 1 };
    },
    async destroy() {},
  };
  const pieces = new Map();
  let most = 0;
  const a = new AheadStream({ fork: async () => engine, liveBusy: () => false, onUpdate: (u) => { pieces.set(u.piece, u); most = Math.max(most, a._queuedS); } });
  for (let s = 0; s < SECONDS; s += 2) {
    a.push({ codec: 'opus', sampleRate: RATE, channels: 1, description: null, frames: Array.from({ length: 2 * FRAMES }, (_, i) => [s + i / FRAMES, 'AA==']) });
  }
  if (jumpTo) setTimeout(() => a.seek(jumpTo), 300);
  await a._chain;
  for (let i = 0; i < 100 && !a._tailDone; i++) await new Promise((r) => setTimeout(r, 100));
  const lines = [...pieces.values()].flatMap((u) => u.lines).sort((x, y) => x.s - y.s);
  let to = jumpTo || 0;
  let lost = 0;
  for (const l of lines) {
    if (l.e <= to) continue;
    lost += Math.max(0, l.s - to) + Math.max(0, l.e - l.s - Number(l.text)); // a gap between pieces, or inside one
    to = l.e;
  }
  lost += Math.max(0, SECONDS - to);
  await a.destroy();
  console.log(`${jumpTo ? `after a jump to ${jumpTo} s` : 'from the start'}: ${lines.length} pieces, ${lost.toFixed(1)} s lost, at most ${Math.round(most)} s decoded and waiting`, a.lastError || '');
  return lost < 0.5 && most < 200;
}

const ok = [await run(0), await run(600)];
console.log(ok.every(Boolean) ? 'ALL QUEUE CHECKS PASSED' : 'FAILED');
process.exit(ok.every(Boolean) ? 0 : 1);
