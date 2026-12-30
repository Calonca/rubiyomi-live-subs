#!/usr/bin/env python3
"""Runs the extension in a headless Chrome of its own (temporary profile) and checks full screen
and the player's keys while the tab is captured.

Chrome shows the full screen of a captured tab inside its tab only, and leaves the window as it
is (FullscreenController::MaybeToggleFullscreenWithinTab). background.js then makes the window
full screen too and puts it back. The test page takes keys as video sites do: F, space, K, J, L,
M, C and the arrows, on the document.

Checks, with captions off and on: F, the player's button and Escape, from a normal and a
maximized window; captions and the word card in full screen; a window that was full screen
before; leaving by the window itself (F11), by another tab, by another page, by closing the tab;
captions stopped in full screen; the player's keys; the text size, from the smallest to the largest,
in a small player, a 1080p one and in full screen.

    python3 tool/test_fullscreen.py [screenshot-dir]
Needs ffmpeg for the test video.
"""

import base64
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless import HeadlessChrome, load_extension  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='rubiyomi-fullscreen-shots-')
os.makedirs(OUT, exist_ok=True)
LINE = 'ある日の暮方の事である。'  # 芥川龍之介「羅生門」(1915), public domain.

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Full screen test</title>
<style>body{margin:0;background:#111}#player{position:relative;width:800px;height:450px;background:#000}
#player:fullscreen{width:100%;height:100%}video{width:100%;height:100%}#full{position:absolute;right:0;bottom:0}</style>
</head><body><div id="player" tabindex="-1"><video id="v" src="/v.webm" loop></video><button id="full">full screen</button></div><script>
const v = document.getElementById('v'), player = document.getElementById('player'), seen = window.seen = [];
const full = () => (document.fullscreenElement ? document.exitFullscreen() : player.requestFullscreen()).catch((e) => seen.push(`error ${e.message}`));
document.getElementById('full').onclick = full;
const keys = {
  f: full, ' ': () => (v.paused ? v.play() : v.pause()), k: () => (v.paused ? v.play() : v.pause()),
  j: () => { v.currentTime -= 10; }, l: () => { v.currentTime += 10; }, m: () => { v.muted = !v.muted; }, c: () => {},
  ArrowLeft: () => { v.currentTime -= 5; }, ArrowRight: () => { v.currentTime += 5; },
  ArrowUp: () => { v.volume = Math.min(1, v.volume + 0.05); }, ArrowDown: () => { v.volume = Math.max(0, v.volume - 0.05); },
};
document.addEventListener('keydown', (e) => { if (!keys[e.key] || e.defaultPrevented) return; seen.push(e.key); keys[e.key](); e.preventDefault(); });
</script></body></html>"""

KEYS = {'f': ('KeyF', 70), 'k': ('KeyK', 75), 'j': ('KeyJ', 74), 'l': ('KeyL', 76), 'm': ('KeyM', 77), 'c': ('KeyC', 67), ' ': ('Space', 32),
        'ArrowLeft': ('ArrowLeft', 37), 'ArrowUp': ('ArrowUp', 38), 'ArrowRight': ('ArrowRight', 39), 'ArrowDown': ('ArrowDown', 40), 'Escape': ('Escape', 27)}


def serve():
    path = os.path.join(tempfile.mkdtemp(prefix='fullscreen-test-'), 'v.webm')
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=320x180:rate=15',
                    '-f', 'lavfi', '-i', 'anullsrc', '-t', '60', '-c:v', 'libvpx', '-b:v', '150k',
                    '-c:a', 'libopus', path], check=True)
    with open(path, 'rb') as f:
        video = f.read()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            data, kind = (video, 'video/webm') if self.path == '/v.webm' else (PAGE.encode(), 'text/html; charset=utf-8')
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f'http://127.0.0.1:{srv.server_address[1]}'


def wait(fn, what, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        last = fn()
        if last:
            return last
        time.sleep(0.05)
    raise AssertionError(f'timed out waiting for {what} (last: {last!r})')


class Bench:
    def __init__(self, chrome, base, ext_dir):
        self.base = base
        self.headless = isinstance(chrome, HeadlessChrome)
        self.b = b = chrome.browser_cdp()
        self.id = load_extension(b, ext_dir, ['http://127.0.0.1/*'])
        self.sw = self.attach(lambda t: t['type'] == 'service_worker' and self.id in t['url'])
        wait(lambda: b.call('Runtime.evaluate', {'expression': "typeof chrome !== 'undefined' && !!chrome.storage", 'returnByValue': True}, session_id=self.sw)['result'].get('value'), 'the extension worker')
        self.ext("chrome.storage.local.set({ asrConfig: { lang: 'ja' } }).then(() => 1)")

    def targets(self):
        return self.b.call('Target.getTargets', {'filter': [{}]})['targetInfos']

    def attach(self, test):
        t = wait(lambda: next((t for t in self.targets() if test(t)), None), 'a target')
        return self.b.call('Target.attachToTarget', {'targetId': t['targetId'], 'flatten': True})['sessionId']

    def ext(self, js):
        return self.b.evaluate(js, session_id=self.sw)

    def page(self, js):
        return self.b.evaluate(js, session_id=self.tab_session)

    def open(self):
        """The test page in a tab of its own, in front."""
        self.target = self.b.call('Target.createTarget', {'url': self.base + '/'})['targetId']
        self.tab_session = self.b.call('Target.attachToTarget', {'targetId': self.target, 'flatten': True})['sessionId']
        wait(lambda: self.page("document.readyState === 'complete' && !!window.seen"), 'the page')
        self.tab, self.window = self.ext("chrome.tabs.query({ active: true, lastFocusedWindow: true }).then(([t]) => [t.id, t.windowId])")
        self.page("document.getElementById('v').play().then(() => 1)")

    def press(self, key):
        code, vk = KEYS[key]
        info = {'key': key, 'code': code, 'windowsVirtualKeyCode': vk, 'nativeVirtualKeyCode': vk}
        if len(key) == 1:
            info['text'] = key
        for kind in ('keyDown', 'keyUp'):
            self.b.call('Input.dispatchKeyEvent', {'type': kind, **info}, session_id=self.tab_session)

    def click(self, js):
        """A real click on the middle of the element that js gives."""
        x, y = self.page(f"(() => {{ const r = ({js}).getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }})()")
        for kind in ('mousePressed', 'mouseReleased'):
            self.b.call('Input.dispatchMouseEvent', {'type': kind, 'x': x, 'y': y, 'button': 'left', 'clickCount': 1}, session_id=self.tab_session)

    def start(self):
        """Captions on. The tab's sound is captured as offscreen.js does it, but by a page of the
        test: without a graphics card the engine would give up and end the capture."""
        tab = next(t for t in self.targets() if t['type'] == 'tab' and t['url'].startswith(self.base))
        self.b.call('Extensions.triggerAction', {'id': self.id, 'targetId': tab['targetId']})  # lets the extension capture the tab
        # The click opens the popup. While it is open, Chrome gives no page full screen; a user's next click closes it.
        popup = wait(lambda: next((t for t in self.targets() if t['type'] == 'page' and f'{self.id}/popup.html' in t['url']), None), 'the popup')
        self.b.call('Target.closeTarget', {'targetId': popup['targetId']})
        wait(lambda: not any(f'{self.id}/popup.html' in t['url'] for t in self.targets()), 'the popup to close')
        self.holder = self.b.call('Target.createTarget', {'url': f'chrome-extension://{self.id}/offscreen.html', 'background': True})['targetId']
        s = self.b.call('Target.attachToTarget', {'targetId': self.holder, 'flatten': True})['sessionId']
        wait(lambda: self.b.evaluate("document.readyState === 'complete' && !!chrome.runtime?.id", session_id=s), "the extension's page")
        stream = self.ext(f'chrome.tabCapture.getMediaStreamId({{ targetTabId: {self.tab} }})')
        self.b.evaluate(f"""navigator.mediaDevices.getUserMedia({{ audio: {{ mandatory: {{ chromeMediaSource: 'tab', chromeMediaSourceId: '{stream}' }} }}, video: false }})
            .then((x) => {{ window.held = x; return 1; }})""", session_id=s)
        self.show()
        assert self.captured()

    def show(self):
        self.ext(f"chrome.scripting.executeScript({{ target: {{ tabId: {self.tab} }}, files: ['japanese.js', 'words_ui.js', 'content.js'] }}).then(() => chrome.tabs.sendMessage({self.tab}, {{ type: 'OVERLAY_SHOW', state: 'running' }})).then(() => 1)")
        self.line()

    def captured(self):
        return self.ext("chrome.tabCapture.getCapturedTabs().then((l) => l.some((t) => t.status === 'active'))")

    def stop(self):
        self.b.call('Target.closeTarget', {'targetId': self.holder})
        wait(lambda: not self.captured(), 'the end of the capture')
        self.ext(f"chrome.tabs.sendMessage({self.tab}, {{ type: 'OVERLAY_HIDE' }}).then(() => 1)")

    def line(self):
        self.ext(f"chrome.tabs.sendMessage({self.tab}, {json.dumps({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': LINE})}).then(() => 1, () => 1)")

    def window_state(self):
        return self.ext(f"chrome.windows.get({self.window}).then((w) => w.state)")

    def set_window(self, state):
        self.ext(f"chrome.windows.update({self.window}, {{ state: '{state}' }}).then(() => 1)")
        wait(lambda: self.window_state() == state, f'a window that is {state}')
        time.sleep(0.4)

    def state(self):
        """[page full screen, window's state, page fills the screen, caption in sight]"""
        full, fills, line = self.page("""(() => { const h = document.getElementById('cohere-live-sub-host'), l = h?.shadowRoot.querySelector('.cls-line:not(.cls-empty)'), r = l?.getBoundingClientRect();
            return [!!document.fullscreenElement, innerHeight === screen.height && innerWidth === screen.width,
              !!r && r.width > 0 && r.top >= 0 && r.bottom <= innerHeight && (!document.fullscreenElement || document.fullscreenElement.contains(h))]; })()""")
        return [full, self.window_state(), fills, line]

    def settle(self, want, what):
        """Waits for [page full screen, window's state, page fills the screen], and sees that it stays so."""
        wait(lambda: self.state()[:3] == want, f'{what}: {want}', 5) if self.state()[:3] != want else None
        time.sleep(0.3)
        assert self.state()[:3] == want, (what, self.state())


FULL = [True, 'fullscreen', True]


def windows(t):
    """In and out, from a normal and a maximized window, captions off and on."""
    # A headless Chrome does not come back to a maximized window by itself either.
    for before in ('normal',) if t.headless else ('normal', 'maximized'):
        t.set_window(before)
        for on in (False, True):
            if on:
                t.start()
            button = lambda: t.click("document.getElementById('full')")  # noqa: E731
            for name, enter, leave in (('F, Escape', lambda: t.press('f'), lambda: t.press('Escape')), ('F, F', lambda: t.press('f'), lambda: t.press('f')), ('button, button', button, button)):
                what = f'{before} window, captions {"on" if on else "off"}, {name}'
                enter()
                t.settle(FULL, what)
                assert t.state()[3] == on, f'{what}: the caption is not in sight'
                leave()
                t.settle([False, before, False], what)
                print('ok', what)
            if on:
                t.stop()


def leaving(t):
    """Every other way out of full screen, with captions on."""
    t.set_window('normal')
    t.start()
    t.press('f')
    t.settle(FULL, 'before F11')
    t.ext(f"chrome.windows.update({t.window}, {{ state: 'normal' }}).then(() => 1)")  # as F11 does
    t.settle([False, 'normal', False], 'the window left full screen')
    print('ok the window taken out of full screen: the page leaves it too')

    for n in (2, 3, 4, 5):
        for _ in range(n):
            t.press('f')
        time.sleep(1)  # which way it ends is up to the page and the timing
        full, state, fills, _ = t.state()
        assert (state == 'fullscreen') == full == fills, (n, t.state())
        if full:
            t.press('f')
        t.settle([False, 'normal', False], f'after F {n} times')
    print('ok F pressed quickly: page and window agree')

    t.press('f')
    t.settle(FULL, 'before the other tab')
    other = t.ext(f"chrome.tabs.create({{ url: 'about:blank', windowId: {t.window} }}).then((x) => x.id)")
    wait(lambda: t.window_state() == 'normal', 'the window back after another tab')
    t.ext(f'chrome.tabs.update({t.tab}, {{ active: true }}).then(() => chrome.tabs.remove({other})).then(() => 1)')
    t.settle([False, 'normal', False], 'back in the tab')
    print('ok another tab')

    t.press('f')
    t.settle(FULL, 'before the stop')
    t.stop()
    t.settle(FULL, 'captions stopped in full screen')
    t.press('Escape')
    t.settle([False, 'normal', False], 'Escape after the stop')
    print('ok captions stopped in full screen: it stays until the page leaves it')

    t.start()
    t.set_window('fullscreen')
    t.press('f')
    t.settle(FULL, 'F in a full screen window')
    t.press('f')
    t.settle([False, 'fullscreen'] + t.state()[2:3], 'a window that was full screen')
    print('ok a window that was full screen before stays so')
    t.set_window('normal')

    t.press('f')
    t.settle(FULL, 'before the other page')
    t.page("void (location.href = '/other')")
    wait(lambda: t.window_state() == 'normal', 'the window back after another page')
    print('ok another page')

    wait(lambda: t.page("document.readyState === 'complete' && location.pathname === '/other'"), 'the other page')
    t.show()
    assert t.captured()
    keep = t.window
    t.press('f')
    t.settle(FULL, 'before closing the tab')
    t.ext(f"chrome.tabs.create({{ url: 'about:blank', windowId: {keep}, active: false }}).then(() => chrome.tabs.remove({t.tab})).then(() => 1)")
    wait(lambda: t.window_state() == 'normal', 'the window back after closing the tab')
    print('ok the tab closed')


def keys(t):
    """The player's keys and the word card, in the window and in full screen."""
    t.set_window('normal')
    t.start()
    card = "!!document.querySelector('.rubiyomi-word-card')"
    for full in (False, True):
        if full:
            t.press('f')
            t.settle(FULL, 'keys in full screen')
        t.page("document.getElementById('v').currentTime = 30")
        for opened in (False, True):
            if opened:
                # Another line under the pointer, and a click on its first word.
                t.line()
                wait(lambda: t.page("!!document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.rw-word')"), 'words in the line')
                t.click("document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.rw-word')")
                wait(lambda: t.page(card), 'the word card')
                assert t.page("document.querySelector('.rubiyomi-word-card').parentNode === (document.fullscreenElement || document.documentElement)"), 'the card is not in sight'
            t.page('seen.length = 0')
            pressed = [k for k in KEYS if k not in ('f', 'Escape')]
            for k in pressed:
                t.press(k)
            assert t.page('seen') == pressed, (t.page('seen'), pressed)
            assert t.page(card) == opened
            print('ok keys', 'in full screen' if full else 'in the window', 'with the card open' if opened else '')
        if full:
            t.press('f')
            t.settle([False, 'normal', False], 'F with a card open')
        else:
            t.press('f')
            t.settle(FULL, 'F with a card open')
            t.press('f')
            t.settle([False, 'normal', False], 'F again')


LONG_LINE = '羅生門の下で、雨やみを待っていた一人の下人は、途方にくれて、'  # 24 characters without the signs, the most a line has
LONG_ENGLISH = 'The servant had been waiting under the gate for a break in the rain, and he had nowhere to go'[:75]
SIZES = [*range(22, 41, 2), *range(44, 81, 4)]


def text_sizes(t):
    """The bar and two rows of the longest line stay in the player at every size."""
    t.set_window('normal')
    t.start()
    root = "document.getElementById('cohere-live-sub-host').shadowRoot"

    def look():
        """Size of the text, rows, and whether the bar and the line are inside the player and the bar is on top."""
        return t.page(f"""(() => {{ const r = {root}, p = document.getElementById('player').getBoundingClientRect(), l = r.querySelector('.cls-slot-bottom .cls-line'), b = r.querySelector('.cls-pill');
            const inside = (e) => {{ const q = e.getBoundingClientRect(); return q.left >= p.left && q.right <= p.right && q.top >= p.top && q.bottom <= p.bottom; }};
            const size = parseFloat(getComputedStyle(l).fontSize), all = [...b.querySelectorAll('button:not([hidden])')];
            const free = all.every((x) => {{ const q = x.getBoundingClientRect(); return x.contains(r.elementFromPoint(q.x + q.width / 2, q.y + q.height / 2)); }});
            return [size, Math.round((l.getBoundingClientRect().height - 12) / (size * 1.42)), inside(l) && inside(b), free]; }})()""")

    def say(text):
        t.ext(f"chrome.tabs.sendMessage({t.tab}, {json.dumps({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': text})}).then(() => 1, () => 1)")
        wait(lambda: t.page(f"{root}.querySelector('.cls-slot-bottom .cls-line').textContent") == text, 'the line')

    def player(w, h):
        # A page as large as the player needs, whatever the window.
        t.b.call('Emulation.setDeviceMetricsOverride', {'width': max(1000, w), 'height': max(640, h), 'deviceScaleFactor': 1, 'mobile': False}, session_id=t.tab_session)
        t.page(f"document.getElementById('player').style.cssText = 'width:{w}px;height:{h}px'")
        time.sleep(0.4)

    def press(label, times=1):
        for _ in range(times):
            t.page(f"{root}.querySelector('[aria-label=\"{label}\"]').click()")

    def saved():
        time.sleep(0.4)
        return t.ext("chrome.storage.local.get('asrOverlayPrefs').then((r) => r.asrOverlayPrefs?.fontSize)")

    def check(what, name=None):
        for lang, text in (('en', LONG_ENGLISH), ('ja', LONG_LINE)):
            t.ext(f"chrome.storage.local.set({{ asrConfig: {{ lang: '{lang}' }} }}).then(() => 1)")
            time.sleep(0.3)
            say(text)
            size, rows, inside, free = look()
            assert rows <= 2 and inside and free, (what, lang, look())
        # The word card, with the bar still free.
        first = f"{root}.querySelector('.cls-slot-bottom .rw-word')"
        wait(lambda: t.page(f'!!{first}'), 'words in the line')
        t.click(first)
        card = "document.querySelector('.rubiyomi-word-card')?.shadowRoot.querySelector('.card')"
        wait(lambda: t.page(f"{card}?.getBoundingClientRect().height > 40"), 'the word card')
        fits, over = t.page(f"""(() => {{ const c = {card}.getBoundingClientRect(), b = {root}.querySelector('.cls-pill').getBoundingClientRect();
            return [c.top >= 0 && c.left >= 0 && c.right <= innerWidth && c.bottom <= innerHeight, c.left < b.right && c.right > b.left && c.top < b.bottom && c.bottom > b.top]; }})()""")
        print(what, '| chosen', saved(), '| shown', size)
        if name:
            t.page(f"{root}.querySelector('.cls-root').classList.remove('cls-quiet')")
            time.sleep(0.3)
            with open(os.path.join(OUT, name), 'wb') as f:
                f.write(base64.b64decode(t.b.call('Page.captureScreenshot', {'format': 'png'}, session_id=t.tab_session)['data']))
        assert fits and not over, what
        t.page("window.dispatchEvent(new PointerEvent('pointerdown'))")  # puts the card away; Escape would also leave full screen
        return size

    # Every step up and down, in a 1080p player.
    player(1920, 1080)
    t.ext("chrome.storage.local.set({ asrConfig: { lang: 'ja' } }).then(() => 1)")
    say(LONG_LINE)
    shown = [look()]
    for _ in SIZES[1:]:
        press('Larger text')
        shown.append(look())
    assert [s for s, *_ in shown] == SIZES and all(r <= 2 and i and f for _, r, i, f in shown), shown
    press('Larger text')
    assert look()[0] == 80 and saved() == 80
    down = []
    for _ in SIZES[1:]:
        press('Smaller text')
        down.append(look()[0])
    assert down == SIZES[-2::-1], down
    press('Larger text', len(SIZES) - 1)
    assert check('1080p player', 'text-80-1080p.png') == 80

    # A small player shows less, and the choice stays. "Larger" cannot do more there.
    player(640, 360)
    small = check('640 x 360 player', 'text-80-small.png')
    assert small < 40, small
    press('Larger text')
    assert saved() == 80
    t.b.call('Emulation.clearDeviceMetricsOverride', session_id=t.tab_session)
    t.page("document.getElementById('player').style.cssText = 'width:640px;height:360px'")
    t.press('f')
    t.settle(FULL, 'full screen with large text')
    assert check('full screen ' + 'x'.join(map(str, t.page('[innerWidth, innerHeight]'))), 'text-80-fullscreen.png') > small
    t.press('f')
    t.settle([False, 'normal', False], 'out of full screen')
    # "Smaller" goes on from what is shown.
    say(LONG_LINE)
    before = look()[0]
    press('Smaller text')
    assert look()[0] < before and saved() < before, (before, look())
    t.ext("chrome.storage.local.remove('asrOverlayPrefs').then(() => 1)")
    t.stop()


def main(chrome=None, parts=(windows, leaving, text_sizes, keys), ext_dir=os.path.join(ROOT, 'extension')):
    base = serve()
    chrome = chrome or HeadlessChrome(extra_args=['--enable-unsafe-extension-debugging', '--window-size=1000,640', '--screen-info={1920x1080}'])
    try:
        t = Bench(chrome, base, ext_dir)
        for part in parts:
            t.open()
            part(t)
        print('ALL FULL SCREEN CHECKS PASSED')
    finally:
        chrome.close()


if __name__ == '__main__':
    main()
