// Load time, lines per second and memory of the word finder's WebAssembly, in Node:
//
//   node tool/word_speed.mjs      after tool/build.sh words dict
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import init, { Words } from '../extension/vendor/words/words_wasm.js';

const lines = readFileSync('target/dict/data/examples.utf', 'utf8').split('\n').filter((l) => l.startsWith('A: ')).filter((_, i) => i % 7 === 0).slice(0, 20000).map((l) => l.slice(3).split('\t')[0]);
const wasm = await init({ module_or_path: readFileSync('extension/vendor/words/words_wasm_bg.wasm') });
const pack = new Uint8Array(execFileSync('xz', ['-dc', 'extension/dict/words.pack.xz'], { maxBuffer: 1 << 30 }));
let t = performance.now();
const words = new Words(pack);
words.words(JSON.stringify([lines[0]]));
const load = performance.now() - t;
t = performance.now();
let found = 0;
for (const l of lines) found += JSON.parse(words.words(JSON.stringify([l])))[0].length;
const s = (performance.now() - t) / 1000;
console.log(`loaded in ${load.toFixed(0)} ms, ${(lines.length / s).toFixed(0)} lines/s (${lines.length} lines, ${found} words), WebAssembly memory ${(wasm.memory.buffer.byteLength / 1e6).toFixed(0)} MB`);
