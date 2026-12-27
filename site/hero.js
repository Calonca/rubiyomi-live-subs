// The example video with its word cards, and the pictures of the popup. All drawn, no engine here.
import { $, Overlay, Player, calm, make, sheet } from './ui.js';

/* t: as written in the line, k: dictionary form, r: reading, s: state of its card, m: meanings, p: kind of word */
const W = (t, r, s, m, p = 'noun', k = t) => ({ t, k, r, s, m: [].concat(m), p: [].concat(p) }),
  NID = 'not-in-deck';
const LINES = [
  {
    a: 0.4,
    b: 4.1,
    w: [
      W('ある日', 'あるひ', 'known', 'one day', 'expression'),
      'の',
      W('暮方', 'くれがた', 'new', 'dusk; evening'),
      'の',
      W('事', 'こと', 'known', ['thing; matter', 'event; occurrence']),
      'である。',
    ],
  },
  {
    a: 4.5,
    b: 9.6,
    w: [
      W('一人', 'ひとり', 'known', ['one person', 'being alone; being by oneself']),
      'の',
      W('下人', 'げにん', NID, 'low-ranking servant'),
      'が、',
      W('羅生門', 'らしょうもん', NID, 'Rashomon (gate in old Kyoto)'),
      'の',
      W('下', 'した', 'known', ['below; under', 'bottom']),
      'で',
      W('雨やみ', 'あまやみ', 'new', 'break in the rain'),
      'を',
      W('待っていた', 'まつ', 'learning', ['to wait', 'to look forward to; to expect'], ['godan verb', 'transitive', 'intransitive'], '待つ'),
      '。',
    ],
  },
  {
    a: 10,
    b: 15.1,
    w: [
      W('広い', 'ひろい', 'known', 'spacious; wide; vast', 'い-adjective'),
      W('門', 'もん', 'due', 'gate'),
      'の',
      W('下', 'した', 'known', ['below; under', 'bottom']),
      'には、この',
      W('男', 'おとこ', 'known', 'man; male'),
      'のほかに',
      W('誰', 'だれ', 'known', 'who', 'pronoun'),
      'もいない。',
    ],
  },
];
$('keys').innerHTML = [
  ['known', '男', 'You know it'],
  ['learning', '待つ', 'Still learning'],
  ['due', '門', 'Review due today'],
  ['new', '暮方', 'New card'],
  [NID, '下人', 'Not in your deck'],
]
  .map(([s, w, d]) => `<div data-state="${s}"><b lang="ja">${w}</b>${d}</div>`)
  .join('');

/* ---- the toolbar popup: markup and rules of the extension's popup.html and popup.css ---- */

for (const pop of document.querySelectorAll('.pop')) {
  const home = pop.dataset.home,
    auto = home === 'ready',
    shadow = pop.attachShadow({ mode: 'open' }),
    body = make('div', 'body');
  body.dataset.home = home;
  body.dataset.lang = auto ? 'auto' : 'ja';
  body.inert = true;
  body.append($('popup').content.cloneNode(true));
  body.querySelector('option').textContent = auto ? 'Automatic' : 'Japanese';
  body.querySelector('#lineNow').append(
    ...LINES[1].w.map((x) => {
      const e = make('span', '', x.t || x);
      if (x.s) e.dataset.state = x.s;
      return e;
    }),
  );
  sheet(shadow, 'popup.css');
  shadow.append(body);
  pop.setAttribute('role', 'img');
  pop.setAttribute(
    'aria-label',
    {
      ready: 'The popup, ready: the title of the tab and the button Start subtitles',
      running: 'The popup while subtitles run: the current line and the button Stop subtitles',
      elsewhere: 'The popup in another tab: Start subtitles here, Go to that tab, Stop subtitles',
    }[home],
  );
}

/* ---- the word card: markup, rules, icons and place as in the extension's words_ui.js ---- */

/* Material Icons by Google, Apache License 2.0 */
const ICONS = {
  more: 'M6 10c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2zm12 0c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2zm-6 0c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2z',
  close: 'M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z',
  open: 'M19 19H5V5h7V3H5c-1.11 0-2 .9-2 2v14c0 1.1.89 2 2 2h14c1.1 0 2-.9 2-2v-7h-2v7zM14 3v2h3.59l-9.83 9.83 1.41 1.41L19 6.41V10h2V3h-7z',
  add: 'M19 13h-6v6h-2v-6H5v-2h6V5h2v6h6v2z',
  copy: 'M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z',
  pause: 'M6 19h4V5H6v14zm8-14v14h4V5h-4z',
};
const STATES = {
  known: 'Known',
  learning: 'Learning',
  due: 'Due',
  failed: 'Failed',
  new: 'New',
  'not-in-deck': 'Not in deck',
  suspended: 'Suspended',
};
const icon = (n) => `<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="${ICONS[n]}"/></svg>`;
/* 待つ + まつ: each run of kanji with the kana it is read as */
function parts(word, reading) {
  const runs = word.match(/[㐀-鿿々]+|[^㐀-鿿々]+/g),
    m = reading.match(new RegExp('^' + runs.map((r) => (/[㐀-鿿]/.test(r) ? '(.+?)' : r)).join('') + '$'));
  let i = 1;
  return runs.map((r) => [r, m && /[㐀-鿿]/.test(r) ? m[i++] : '']);
}
function Card(box, overlay, { onOpen, onClose }) {
  const host = make('div', 'cardhost'),
    shadow = host.attachShadow({ mode: 'open' });
  sheet(shadow, 'card.css');
  host.setAttribute('role', 'group');
  host.setAttribute('aria-label', 'Word card');
  let card = null;
  function open(word, span, keys) {
    if (card?.span === span) return close();
    close();
    const at = (e) => {
        const r = e.getBoundingClientRect(),
          b = box.getBoundingClientRect();
        return { x: r.left - b.left, y: r.top - b.top, w: r.width, h: r.height };
      },
      w = at(span),
      line = at(overlay.now),
      bar = at(overlay.pill),
      sw = box.clientWidth,
      sh = box.clientHeight,
      width = sw < 480 ? sw - 16 : 300,
      across = (x) => Math.max(8, Math.min(x, sw - width - 8));
    /* from the word on, above the line, and above the bar where the card would reach it */
    const top = across(w.x) < bar.x + bar.w ? Math.min(line.y, bar.y) : line.y;
    card = {
      word,
      span,
      options: false,
      message: '',
      css: `width:${width}px;left:${across(w.x)}px;bottom:${sh - top + 8}px;max-height:${Math.min(innerHeight * 0.4, top - 16)}px`,
    };
    span.setAttribute('aria-expanded', 'true');
    box.append(host);
    render();
    if (keys) shadow.querySelector('.flip').focus();
    onOpen();
  }
  function close() {
    if (!card) return;
    const { span } = card,
      inside = host.contains(document.activeElement);
    span.removeAttribute('aria-expanded');
    card = null;
    host.remove();
    if (inside && span.isConnected) span.focus({ preventScroll: true });
    onClose();
  }
  function act(state, message) {
    card.word.s = state;
    card.message = message;
    for (const l of LINES) for (const x of l.w) if (x.k && x.k === card.word.k) x.s = state;
    for (const e of overlay.now.children) if (e.textContent === card.word.t) e.dataset.state = state;
    render();
  }
  function render() {
    const { word: x, options } = card,
      had = shadow.activeElement?.className,
      grades = [
        ['Again', 'failed'],
        ['Hard', 'learning'],
        ['Good', 'known'],
        ['Easy', 'new'],
      ],
      b = make('div', 'card');
    b.style.cssText = card.css;
    b.innerHTML =
      `<div class="head"><div class="spelt" lang="ja">${parts(x.k, x.r)
        .map(([t, r]) => `<span class="part"><span class="over">${r}</span><span class="big">${t}</span></span>`)
        .join(
          '',
        )}</div><button type="button" class="flip" title="${options ? 'Back' : 'Options'}" aria-label="${options ? 'Back' : 'Options'}">${icon(options ? 'close' : 'more')}</button></div>` +
      (options
        ? ''
        : `<div class="chips"><span class="chip" data-state="${x.s}">${STATES[x.s]}</span>${x.p.map((p) => `<span class="chip">${p}</span>`).join('')}</div>`) +
      (card.message ? `<div class="message" role="status">${card.message}</div>` : '') +
      (options
        ? `<div class="scroll"><button type="button" class="tile" data-do="copy">${icon('copy')}<span>Copy</span></button><a class="tile" href="https://jpdb.io/search?q=${encodeURIComponent(x.k)}" target="_blank" rel="noopener noreferrer">${icon('open')}<span>Open on jpdb.io</span></a><div class="on">Anki · deck Japanese</div><button type="button" class="tile" data-do="add">${icon('add')}<span>Add to Japanese</span></button><button type="button" class="tile" data-do="suspend">${icon('pause')}<span>Suspend</span></button></div>${x.s === NID ? '' : `<div class="grades">${grades.map(([l, s]) => `<button type="button" class="grade" data-state="${s}">${l}</button>`).join('')}</div>`}`
        : `<div class="scroll">${x.m.map((m, i) => `<div class="meaning"><span class="number">${i + 1}.</span><span class="gloss">${m}</span></div>`).join('')}</div>`);
    shadow.replaceChildren(b);
    b.querySelector('.flip').onclick = () => {
      card.options = !card.options;
      card.message = '';
      render();
    };
    b.onclick = (e) => {
      const t = e.target.closest('[data-do],.grade');
      if (!t) return;
      const say = (m) => {
        if (card) {
          card.message = m;
          render();
        }
      };
      if (t.dataset.do === 'copy') {
        const done = () => say('Copied.'),
          fail = () => say("Couldn't copy.");
        navigator.clipboard ? navigator.clipboard.writeText(x.k).then(done, fail) : fail();
      } else if (t.dataset.do === 'add') act('new', 'Added.');
      else if (t.dataset.do) act('suspended', 'Suspend: done.');
      else {
        const g = t.textContent;
        act(g === 'Again' || (x.s === 'new' && g !== 'Easy') ? 'learning' : 'known', `Graded ${g}.`);
      }
    };
    if (had) (shadow.querySelector('.' + had.split(' ')[0]) || shadow.querySelector('.flip')).focus();
  }
  /* a press elsewhere or Escape puts it away */
  addEventListener(
    'pointerdown',
    (e) => {
      if (card && !e.composedPath().includes(host) && !e.target.closest?.('.rw-word')) close();
    },
    true,
  );
  addEventListener('keydown', (e) => {
    if (e.key === 'Escape') close();
  });
  return {
    open,
    close,
    get on() {
      return !!card;
    },
  };
}

/* ---- the mock video ---- */
{
  let shown,
    resume = false,
    heard = 0,
    swallow = false,
    started = false;
  const box = $('screen'),
    hit = $('hit'),
    sun = $('sun'),
    birds = $('birds');
  const card = () => theCard,
    overlay = Overlay(box, {
      letters: 15.5,
      bottom: 48,
      onWord: (x, e, k) => card().open(x, e, k),
      onClose: () => {
        card().close();
      },
    });
  const P = Player({
    hit,
    seek: $('seek'),
    what: 'the example video',
    draw(t, d, on) {
      const l = LINES.find((l) => t >= l.a && t < l.b);
      if (l !== shown) {
        shown = l;
        overlay.line(l?.w, { lang: 'ja', fade: on && !calm });
      }
      overlay.status(t < heard - 0.3 ? 'Cached' : 'Look-ahead');
      heard = Math.max(heard, t);
      if (!calm) {
        sun.setAttribute('transform', `translate(0 ${t * 2.2})`);
        birds.setAttribute('transform', `translate(${t * 9} ${-t * 2.5})`);
      }
    },
  });
  /* while a word card is open the video waits; a press on the video then only closes the card */
  addEventListener(
    'pointerdown',
    (e) => {
      swallow = theCard.on && (e.target === hit || hit.contains(e.target));
    },
    { capture: true },
  );
  const theCard = Card(box, overlay, {
    onOpen() {
      resume = P.on;
      P.pause();
      hit.classList.add('held');
    },
    onClose() {
      hit.classList.remove('held');
      if (resume) P.play();
      resume = false;
    },
  });
  const toggle = hit.onclick;
  hit.onclick = () => {
    if (swallow) {
      swallow = false;
      return;
    }
    if (theCard.on) {
      resume = false;
      theCard.close();
    }
    toggle();
  };
  P.load(15);
  if (calm) P.go(5);
  else {
    const seen = new IntersectionObserver(
      (e) => {
        if (e.at(-1).isIntersecting && !started) {
          started = true;
          seen.disconnect();
          P.play();
        }
      },
      { threshold: 0.5 },
    );
    seen.observe(box);
    box.addEventListener('pointerdown', () => (started = true), { once: true });
  }
}
