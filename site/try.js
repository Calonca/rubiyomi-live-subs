// The stage where visitors speak or open a file. Its states: idle, live (the microphone), file (its own
// player), panel (a download, a wait or a problem).
import { LANGUAGES } from './engine/engine_bridge.js';
import { Problem, changeLanguage, listen, openFile } from './engine.js';
import { $, Overlay, Player, calm, clock, make } from './ui.js';

const stage = $('stage');
const media = $('media');
const canvas = $('wave').firstElementChild;
let levels = []; // the moving wave
let result = null; // the file on the stage
let shown;
let delays = []; // ms from the sound to its text, of the last steps with new words
let delayAt = 0; // when the figure was last written
let heardIn; // the chosen language that is in use
let job = new AbortController(); // the microphone or file at work
let repeat = start; // what Try again does

const overlay = Overlay(stage, {
  letters: 17.5,
  onClose() {
    if (stage.dataset.state === 'live') {
      home();
      return true;
    }
  },
});
stage.insertBefore(overlay.root, stage.querySelector('.col').nextSibling);
for (const { code, name } of LANGUAGES) $('lang').append(new Option(name, code, code === 'auto', code === 'auto'));
const lang = () => $('lang').value;
const say = (s) => ($('say').textContent = s);
const automatic = [...$('lang').options].find((o) => o.value === 'auto');
/** Beside "Automatic": the language that the model hears. */
function showDetected(code) {
  const name = lang() === 'auto' && LANGUAGES.find((l) => l.code === code)?.name;
  const text = name ? `Automatic (${name})` : 'Automatic';
  if (automatic.text !== text) automatic.text = text;
}

function note(text) {
  $('tag').hidden = !text;
  $('tag').textContent = text;
}
function set(state) {
  stage.dataset.state = state;
  note('');
  showDetected(null);
  $('acts').hidden = state !== 'file';
  if (state !== 'file') {
    P.pause();
    stage.dataset.kind = '';
    if (media.hasAttribute('src')) {
      media.removeAttribute('src');
      media.load();
    }
  }
  overlay.place();
}
function wave(peaks, done) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    d = devicePixelRatio || 1;
  if (!w) return;
  canvas.width = w * d;
  canvas.height = h * d;
  const g = canvas.getContext('2d'),
    n = Math.floor(w / 7);
  g.scale(d, d);
  for (let i = 0; i < n; i++) {
    let p;
    if (done === undefined) p = peaks[peaks.length - n + i] || 0;
    else {
      p = 0;
      const k = peaks.length / n;
      for (let j = Math.floor(i * k); j < Math.max((i + 1) * k, Math.floor(i * k) + 1); j++) p = Math.max(p, peaks[j] || 0);
    }
    const x = Math.max(4, p * h);
    g.fillStyle = (done === undefined ? p > 0 : i / n < done) ? '#e8a33d' : '#93866f';
    g.beginPath();
    g.roundRect(i * 7, (h - x) / 2, 4, x, 2);
    g.fill();
  }
}
const P = Player({
  hit: $('hit2'),
  seek: $('seek2'),
  what: 'with subtitles',
  draw(t, d, on) {
    if (!result) return;
    $('time').textContent = `${clock(t)} / ${clock(d)}`;
    wave(result.peaks, t / d);
    /* before the first play the first line is there already */
    const l = t === 0 && !on ? result.lines[0] : result.lines.find((l) => t >= l.a && t < l.b);
    if (l?.text !== shown) {
      shown = l?.text;
      overlay.line(shown, { lang: l?.lang || '', fade: on && !calm });
      if (l) showDetected(l.lang);
    }
  },
});
const redraw = new ResizeObserver(() => {
  if (result) wave(result.peaks, P.t / result.duration);
  else wave(levels);
});
redraw.observe(canvas);

/**
 * The delay of the text just written, until the browser has drawn it. It counts from the start of the sound
 * that brought the text, so the 0.1 s in which that sound is collected is in it.
 */
function measure(heardFrom) {
  if (document.hidden) return; // nothing is drawn until the page is seen again
  const of = job;
  requestAnimationFrame(() =>
    setTimeout(() => {
      const now = performance.timeOrigin + performance.now();
      if (of !== job || document.hidden) return;
      delays = [...delays.slice(-8), now - heardFrom];
      if (now - delayAt < 1000) return;
      delayAt = now;
      $('ms').textContent = Math.round([...delays].sort((a, b) => a - b)[delays.length >> 1]);
      $('delay').hidden = false;
    }),
  );
}

/** Ends what is at work and gives what the microphone or the next file tells the page. */
function begin(again) {
  job.abort();
  if (result) URL.revokeObjectURL(result.url);
  result = null;
  repeat = again;
  const mine = (job = new AbortController());
  const on = {
    wait: (title, text) => panel({ title, text, buttons: [['Cancel', home]] }),
    progress(p) {
      if (!$('panel').querySelector('progress')) panel(PANELS.download);
      progress(p);
    },
    started: listening,
    level(v) {
      levels = [...levels.slice(-200), v]; // as many bars as fit
      if (!calm) wave(levels);
    },
    line({ text, done, lang, heardFrom }) {
      overlay.line(text, { live: !done, lang: lang || '', fade: !calm });
      if (text) showDetected(lang);
      if (text && !done) measure(heardFrom); // a finished line waited for the silence after it
    },
    ended: () => problem(new Problem({ see: 'nomic' })),
    lines: (r) => r === result && showWritten(),
    problem,
  };
  // What comes from something that was cancelled is dropped.
  for (const [name, f] of Object.entries(on)) on[name] = (...args) => mine.signal.aborted || f(...args);
  return { on, signal: mine.signal };
}

/** Shows what went wrong, and frees the microphone and the engine. */
function problem(e) {
  job.abort();
  if (!(e instanceof Problem)) console.error(e);
  panel(PANELS[e.see] || { title: e.title || 'Something went wrong', text: e.text || `The browser said: ${e.message}`, buttons: [TRY_AGAIN] });
}

async function start() {
  const { on, signal } = begin(start);
  heardIn = lang();
  try {
    await listen(heardIn, on, signal);
  } catch (e) {
    if (!signal.aborted) problem(e);
  }
}

function listening() {
  levels = [];
  delays = [];
  delayAt = 0;
  $('delay').hidden = true;
  set('live');
  overlay.open(true);
  overlay.clear();
  overlay.low(36);
  overlay.status('Live');
  $('name').textContent = 'Listening';
  $('time').textContent = '';
  say('Listening');
  wave(levels);
  $('stop').focus({ preventScroll: true });
  applyLanguage(); // it may have been changed during a download
}

async function open(file) {
  if (!file) return;
  const { on, signal } = begin(() => open(file));
  heardIn = lang();
  panel({ title: 'Opening the file', text: file.name });
  try {
    const r = await openFile(file, heardIn, on, signal);
    if (!signal.aborted) load(r);
  } catch (e) {
    if (!signal.aborted) problem(e);
  }
}

function load(r) {
  result = r;
  shown = undefined;
  set('file');
  stage.dataset.kind = r.video ? 'video' : 'audio';
  $('name').textContent = r.name;
  overlay.open(true);
  overlay.clear();
  overlay.low(r.video ? 62 : 36);
  overlay.status('Look-ahead');
  media.src = r.url;
  P.load(r.duration, media);
  showWritten();
  say('The file is open');
  $('hit2').focus({ preventScroll: true });
  applyLanguage();
}

/** The note at the top while the subtitles of a file are being written, or if there are none. */
function showWritten() {
  const { finished, heard, duration, lines } = result;
  if (!finished) note(`Subtitles written up to ${clock(heard)} of ${clock(duration)}`);
  else note(lines.length ? '' : 'No speech was recognised');
  P.show();
}

const pick = () => $('file').click();
const TRY_AGAIN = ['Try again', () => repeat(), 1];
const OPEN = ['Open an audio or video file', pick];
const VULKAN = 'chrome://flags/#enable-vulkan'; // pages cannot link to it
/* what to say when it cannot go on; the download as in the extension's popup */
const PANELS = {
  download: {
    title: 'Downloading the speech file',
    text: 'This happens only once. The subtitles start when it finishes.',
    bar: true,
    buttons: [['Cancel', home]],
  },
  mic: {
    title: 'The browser did not allow the microphone',
    text: 'Allow the microphone for this page in the address bar, then try again. You can also open a file.',
    buttons: [TRY_AGAIN, OPEN],
  },
  nomic: {
    title: 'The microphone does not work',
    text: 'Check that it is connected and that no other program uses it, then try again. You can also open a file.',
    buttons: [TRY_AGAIN, OPEN],
  },
  gpu: {
    title: 'This browser cannot use your graphics card',
    text: [
      'The speech model needs WebGPU. In Chrome, open Settings, go to System, turn on graphics acceleration, and restart Chrome. On Linux, turn on ',
      make('code', '', VULKAN),
      ' too.',
    ],
    buttons: [TRY_AGAIN, ['Copy the Linux address', (e) => copy(e.target)]],
  },
  file: {
    title: 'Your browser cannot read the sound in this file',
    text: 'Try MP3, WAV, M4A, MP4 or WebM.',
    buttons: [
      ['Open another file', pick, 1],
      ['Start subtitles', start],
    ],
  },
  long: {
    title: 'This file is too long',
    text: 'Files can be up to 30 minutes long and 500 MB.',
    buttons: [
      ['Open another file', pick, 1],
      ['Start subtitles', start],
    ],
  },
};
const copy = (button) =>
  navigator.clipboard.writeText(VULKAN).then(
    () => (button.textContent = 'Copied'),
    () => (button.textContent = 'Could not copy'),
  );
function panel(x) {
  const box = $('panel');
  const text = make('p');
  text.append(...[].concat(x.text));
  set('panel');
  box.replaceChildren(make('b', '', x.title), text);
  if (x.bar) {
    const bar = make('progress'),
      s = make('small');
    bar.setAttribute('aria-label', 'Download');
    s.append(make('span'), make('span'));
    box.append(bar, s);
  }
  if (x.buttons) {
    const row = make('div');
    row.append(
      ...x.buttons.map(([l, f, main]) => {
        const b = make('button', 'soft' + (main ? ' on' : ''), l);
        b.onclick = f;
        return b;
      }),
    );
    box.append(row);
  }
  say(x.title);
}
function progress({ done, all, speed }) {
  const box = $('panel');
  const bar = box.querySelector('progress');
  bar.max = all;
  bar.value = done;
  const [a, b] = box.querySelector('small').children;
  a.textContent = `${Math.round(done)} of ${Math.round(all)} MB`;
  b.textContent = speed ? `${speed < 10 ? speed.toFixed(1) : Math.round(speed)} MB/s` : '';
}
function home() {
  job.abort();
  if (result) URL.revokeObjectURL(result.url);
  result = null;
  set('idle');
  say('');
  $('start').focus({ preventScroll: true });
}
$('start').onclick = $('speak').onclick = start;
$('pick').onclick = $('pick2').onclick = pick;
$('stop').onclick = home;
$('file').onchange = (e) => {
  open(e.target.files[0]);
  e.target.value = '';
};
let depth = 0;
const over = (v) => stage.classList.toggle('over', v);
stage.ondragenter = () => {
  depth++;
  over(true);
};
stage.ondragleave = () => {
  if (--depth <= 0) {
    depth = 0;
    over(false);
  }
};
stage.ondragover = (e) => e.preventDefault();
stage.ondrop = (e) => {
  e.preventDefault();
  depth = 0;
  over(false);
  open(e.dataTransfer.files[0]);
};
/** Live subtitles go on in the new language, with the line being spoken. Those of a file are written again. */
function applyLanguage() {
  if (lang() === heardIn) return;
  showDetected(null);
  if (stage.dataset.state === 'live') changeLanguage((heardIn = lang()));
  else if (stage.dataset.state === 'file') open(result.file);
}
$('lang').onchange = applyLanguage;
