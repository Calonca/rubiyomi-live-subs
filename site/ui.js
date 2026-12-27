// What the example video and the stage share: the subtitles over a picture, and play, pause and seek.
export const $ = (i) => document.getElementById(i);
export const calm = matchMedia('(prefers-reduced-motion:reduce)').matches;
export const make = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
/** A shadow root's own rules: a style element would need 'unsafe-inline' in the page's policy. */
export const sheet = async (root, file) => {
  const css = new CSSStyleSheet();
  root.adoptedStyleSheets = [css];
  css.replaceSync(await (await fetch(new URL(file, import.meta.url))).text());
};
export const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

/* ---- the subtitles over a video: markup, sizes and place as in the extension's content.js ---- */
export function Overlay(box, { letters, onWord, onClose, bottom = 36 }) {
  const SIZES = [14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 44, 48];
  let size = 22,
    shown = 22,
    state = 'empty',
    timer = 0;
  const root = make('div', 'cls-root'),
    pill = make('div', 'cls-pill'),
    status = make('span', 'cls-status-text'),
    stage = make('div', 'cls-stage');
  const button = (label, html, cls, press) => {
    const b = make('button', 'cls-btn ' + cls);
    b.type = 'button';
    b.title = label;
    b.setAttribute('aria-label', label);
    b.innerHTML = html;
    b.onclick = press;
    return b;
  };
  const again = make('button', 'soft again', 'Start subtitles');
  again.hidden = true;
  again.onclick = () => {
    open(true);
    pill.querySelector('button').focus();
  };
  const open = (on) => {
    root.hidden = !on;
    again.hidden = on;
  };
  pill.append(
    make('span', 'cls-dot'),
    status,
    button('Smaller text', 'A', '', () => {
      size = SIZES.findLast((s) => s < Math.min(size, shown)) ?? 14;
      place();
    }),
    button('Larger text', 'A', 'cls-larger', () => {
      if (shown >= size) {
        size = SIZES.find((s) => s > size) ?? 48;
        place();
      }
    }),
    button('Stop subtitles', '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>', '', () => {
      if (onClose?.()) return;
      open(false);
      again.focus();
    }),
  );
  const [old, now] = ['top', 'bottom'].map((n) => {
    const s = make('div', 'cls-slot cls-slot-' + n),
      l = make('div', 'cls-line cls-empty');
    l.dir = 'auto';
    s.append(l);
    stage.append(s);
    return l;
  });
  root.append(pill, stage);
  box.append(root, again);
  function place() {
    const w = box.clientWidth,
      h = box.clientHeight;
    if (!w) return;
    const room = w - 32,
      low = Math.max(bottom, Math.min(68, h * 0.09));
    shown = Math.max(14, Math.min(size, Math.floor((room - 28) / letters), Math.floor((h - low - 64) / 2.84)));
    root.style.setProperty('--cls-font-size', shown + 'px');
    const width = Math.max(240, Math.min(Math.max(860, shown * letters + 28), room));
    root.style.width = width + 'px';
    root.style.left = (w - width) / 2 + 'px';
    root.style.bottom = low + 'px';
  }
  const sizes = new ResizeObserver(place);
  sizes.observe(box);
  const empty = (l) => {
    l.className = 'cls-line cls-empty';
    l.replaceChildren();
  };
  return {
    root,
    pill,
    now,
    place,
    open,
    status: (s) => (status.textContent = s),
    low: (px) => {
      bottom = px;
      place();
    },
    /* text: a string, or a list of words. A finished line fades away under the next one. */
    line(text, { live = false, lang = '', fade = true } = {}) {
      if (state === 'done' && fade) {
        clearTimeout(timer);
        old.replaceChildren(...[...now.childNodes].map((n) => document.createTextNode(n.textContent)));
        old.className = 'cls-line';
        void old.offsetWidth;
        old.classList.add('cls-under');
        timer = setTimeout(() => empty(old), 1550);
      }
      if (!text || !text.length) {
        empty(now);
        state = 'empty';
        return;
      }
      now.className = 'cls-line';
      now.lang = lang;
      now.replaceChildren(
        ...[].concat(text).map((x) => {
          if (!x.t) return document.createTextNode(x);
          const e = make('span', 'rw-word', x.t);
          e.dataset.state = x.s;
          e.role = 'button';
          e.tabIndex = 0;
          e.onclick = () => onWord(x, e);
          e.onkeydown = (k) => {
            if (k.key === 'Enter' || k.key === ' ') {
              k.preventDefault();
              onWord(x, e, true);
            }
          };
          return e;
        }),
      );
      old.style.setProperty('--cls-wipe', now.offsetWidth + 'px');
      state = live ? 'live' : 'done';
    },
    clear() {
      empty(now);
      empty(old);
      clearTimeout(timer);
      state = 'empty';
    },
  };
}

/* ---- play, pause, seek: a click on the picture, Space, or the bar. Nothing repeats by itself. ---- */
export function Player({ hit, seek, what, draw }) {
  let t = 0,
    dur = 1,
    on = false,
    media = null,
    last = 0,
    raf = 0;
  const over = () => t >= dur - 0.05;
  function show() {
    const s = on ? 'pause' : over() ? 'replay' : 'play';
    hit.dataset.show = s;
    hit.setAttribute('aria-label', `${{ pause: 'Pause', play: 'Play', replay: 'Play again:' }[s]} ${what}`);
    seek.max = dur;
    seek.value = t;
    seek.setAttribute('aria-valuetext', `${clock(t)} of ${clock(dur)}`);
    seek.style.setProperty('--p', (t / dur) * 100 + '%');
    draw(t, dur, on);
  }
  function tick(n) {
    if (!on) return;
    t = media ? media.currentTime : t + Math.min(0.25, (n - last) / 1000);
    last = n;
    if (media ? media.ended : t >= dur) {
      t = dur;
      on = false;
    }
    show();
    if (on) raf = requestAnimationFrame(tick);
  }
  function play() {
    if (on) return;
    if (over()) go(0);
    on = true;
    last = performance.now();
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(tick);
    media?.play().catch(() => {
      on = false;
      show();
    });
    show();
  }
  function pause() {
    on = false;
    media?.pause();
    show();
  }
  function go(s) {
    t = s;
    if (media) media.currentTime = s;
    show();
  }
  hit.onclick = () => (on ? pause() : play());
  seek.oninput = () => go(+seek.value);
  return {
    play,
    pause,
    go,
    show,
    load(d, m = null) {
      on = false;
      media?.pause();
      dur = d;
      media = m;
      t = 0;
      show();
    },
    get on() {
      return on;
    },
    get t() {
      return t;
    },
  };
}
