#!/usr/bin/env python3
"""Runs the extension in a headless Chrome of its own (temporary profile) and checks the word
card on Japanese subtitles and the popup, end to end but for the speech model: caption lines are sent to the
tab as the engine sends them. A stand-in AnkiConnect answers for Anki.

Checks: the bundled dictionary unpacks and loads in the offscreen document; the words of the
captions are found offline and coloured by their Anki state; a click opens the word card; its
options face grades the card in Anki; English captions stay plain text; the popup says where the
subtitles come from, and in which tab, also after that tab went to another page or site.

A line stays while the pointer is on it or on the word card, and goes 10 s after the pointer has left.

    python3 tool/test_menu.py [screenshot-dir]
"""

import base64
import http.server
import json
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless import HeadlessChrome  # noqa: E402
import test_fullscreen  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT_DIR = os.path.join(ROOT, 'extension')
OUT = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='rubiyomi-subs-shots-')
os.makedirs(OUT, exist_ok=True)

# 芥川龍之介「羅生門」(1915), public domain.
LINE_1 = 'ある日の暮方の事である。一人の下人が、羅生門の下で雨やみを待っていた。'
LINE_2 = '広い門の下には、この男のほかに誰もいない'

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Captions test</title>
<style>body{margin:0;background:#111;font-family:sans-serif}video{display:block;margin:40px auto;width:1120px;height:630px;background:#26323f}</style>
</head><body><video id="v" muted poster="data:image/svg+xml;utf8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='9'%3E%3ClinearGradient id='g' x2='1' y2='1'%3E%3Cstop offset='0' stop-color='%23345'/%3E%3Cstop offset='1' stop-color='%23123'/%3E%3C/linearGradient%3E%3Crect width='16' height='9' fill='url(%23g)'/%3E%3C/svg%3E"></video></body></html>"""

# ------------------------------------------------------------------ servers

anki_calls = []
# Three notes: 下人 (learning), 待つ (new), 雨 (known).
NOTES = {1: '下人', 2: '待つ', 3: '雨'}


def anki_answer(body):
    action, params = body['action'], body.get('params', {})
    anki_calls.append(action)
    if action == 'requestPermission':
        return {'permission': 'granted'}
    if action == 'deckNames':
        return ['Default', '日本語']
    if action == 'modelNames':
        return ['Basic', 'Vocab']
    if action == 'modelFieldNames':
        return ['Word', 'Reading', 'Meaning', 'Sentence']
    if action == 'findNotes':
        q = params['query']
        ids = list(NOTES)
        if 'nid:' in q:
            ids = [int(q.split('nid:')[1].split()[0])]
        if 'is:new' in q:
            return [n for n in ids if n == 2]
        if 'is:learn' in q:
            return [n for n in ids if n == 1]
        if 'is:due' in q or 'is:suspended' in q:
            return []
        return ids
    if action == 'notesInfo':
        return [{'noteId': n, 'fields': {'Word': {'value': NOTES[n], 'order': 0}}} for n in params['notes'] if n in NOTES]
    if action == 'findCards':
        return [500 + int(params['query'].split('nid:')[1])]
    if action == 'answerCards':
        return [True]
    if action == 'addNote':
        return 99
    return None


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        data = PAGE.encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        data = json.dumps({'result': anki_answer(body), 'error': None}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve():
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


# ------------------------------------------------------------------ helpers

def wait(fn, what, timeout=60, every=0.25):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = fn()
        if last:
            return last
        time.sleep(every)
    raise AssertionError(f'timed out waiting for {what} (last: {last!r})')


FLAG_JS = """(() => {
  const all = (r) => [...r.querySelectorAll('*')].flatMap((e) => [e, ...(e.shadowRoot ? all(e.shadowRoot) : [])]);
  const e = all(document).find((x) => x.id === '%s');
  if (!e) return null;
  const r = e.getBoundingClientRect(), s = e.querySelector('select') || all(e.shadowRoot || e).find((x) => x.tagName === 'SELECT');
  return { title: (e.shadowRoot || e).querySelector('h2, h3')?.textContent.trim(), choices: s ? [...s.options].map((o) => o.textContent.trim()) : [], top: Math.round(r.top), seen: r.height > 0 && r.top >= 0 && r.bottom <= innerHeight };
})()"""


def popup_in(t, target):
    """Opens the popup in a tab of the Bench t, as a click on the icon does. Its DevTools session."""
    page = next(x for x in t.targets() if x['targetId'] == target)
    tab = next(x for x in t.targets() if x['type'] == 'tab' and x['url'] == page['url'])
    t.b.call('Extensions.triggerAction', {'id': t.id, 'targetId': tab['targetId']})
    t.popup = wait(lambda: next((x for x in t.targets() if x['type'] == 'page' and f'{t.id}/popup.html' in x['url']), None), 'the popup')['targetId']
    s = t.b.call('Target.attachToTarget', {'targetId': t.popup, 'flatten': True})['sessionId']
    wait(lambda: t.b.evaluate("!!document.body?.dataset.home", session_id=s), 'the first screen')
    return s


def tabs_and_sites():
    """The popup, opened as a click on the icon does, in the tab with the subtitles and in another.
    The sites are names for this computer that the extension has no access to beforehand."""
    base = 'http://www.one.test:' + test_fullscreen.serve().rsplit(':', 1)[1]
    other = base.replace('www.one', 'two')
    chrome = HeadlessChrome(extra_args=['--enable-unsafe-extension-debugging', '--window-size=1280,800', '--host-resolver-rules=MAP *.test 127.0.0.1'])
    try:
        t = test_fullscreen.Bench(chrome, base, EXT_DIR)
        b = t.b
        t.open()
        t.start()
        t.ext("chrome.offscreen.createDocument({ url: 'offscreen.html', reasons: ['AUDIO_PLAYBACK'], justification: 'test' }).then(() => true)")
        off = t.attach(lambda x: x['url'].endswith('/offscreen.html') and x['targetId'] != t.holder)
        ask = lambda m: b.evaluate(f'chrome.runtime.sendMessage({json.dumps(m)})', session_id=off)  # noqa: E731
        first, first_target = t.tab, t.target
        send = lambda m: t.ext(f'chrome.tabs.sendMessage({first}, {json.dumps(m)}).then(() => 1, () => 1)')  # noqa: E731
        badge = lambda tab: t.ext(f'chrome.action.getBadgeText({{ tabId: {tab} }})')  # noqa: E731
        # The state that a start with the speech engine leaves.
        t.ext(f"chrome.storage.session.set({{ asrLiveSession: {{ state: 'running', activeTabId: {first} }} }}).then(() => 1)")
        ask({'type': 'GET_STATE'})
        b.evaluate("void chrome.runtime.sendMessage({ type: 'STATUS_UPDATE', state: 'running' }).catch(() => {})", session_id=off)
        wait(lambda: badge(first) == 'ON', 'the mark on the icon')

        open_popup = lambda target: popup_in(t, target)  # noqa: E731

        def close_popup():
            b.call('Target.closeTarget', {'targetId': t.popup})
            wait(lambda: not any(f'{t.id}/popup.html' in x['url'] for x in t.targets()), 'the popup to close')

        def seen(s):
            """What the popup shows: its screen, the word in the header, the texts."""
            return b.evaluate("""(() => { const e = (i) => document.getElementById(i), shown = (x) => (x.checkVisibility() ? x.innerText : null);
                return { home: document.body.dataset.home, label: shown(e('label')), line: shown(e('lineNow')), site: shown(e('otherSite')), title: shown(e('otherTitle')),
                  delay: !e('delay').hidden, buttons: [...document.querySelectorAll('#home .pane button')].filter((x) => x.checkVisibility()).map((x) => x.textContent) }; })()""", session_id=s)

        def popup_is(s, what, **want):
            return wait(lambda: (lambda g: g if all(g[k] == v for k, v in want.items()) else None)(seen(s)), f'{what}: {want}, not {seen(s)}', 8)

        def shot(s, name):
            with open(os.path.join(OUT, name), 'wb') as f:
                f.write(base64.b64decode(b.call('Page.captureScreenshot', {'format': 'png'}, session_id=s)['data']))

        # In the tab with the subtitles: the popup says what the bar says.
        t.page("document.title = 'First page'")
        t.ext(f"chrome.scripting.executeScript({{ target: {{ tabId: {first} }}, files: ['subs_cache.js'] }}).then(() => 1)")
        s = open_popup(first_target)
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': LINE_2, 'latencyMs': 180})
        b.evaluate("void chrome.runtime.sendMessage({ type: 'SUBTITLE_UPDATE', tabId: -1, latencyMs: 180 }).catch(() => {})", session_id=off)
        popup_is(s, 'live', home='running', label='Live', line=LINE_2, delay=True)
        shot(s, 'popup-live.png')
        t.page("document.getElementById('v').currentTime = 0")
        ahead = {'type': 'AHEAD_UPDATE', 'from': 0, 'heardTo': 40, 'lines': [{'text': LINE_1[:12], 's': 0, 'e': 39}]}
        wait(lambda: send(ahead) and seen(s)['label'] == 'Look-ahead', 'the word for look-ahead')
        popup_is(s, 'look-ahead', home='running', label='Look-ahead', line=LINE_1[:12], delay=False)
        shot(s, 'popup-look-ahead.png')
        t.page("document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.cls-root').classList.remove('cls-quiet')")
        time.sleep(0.3)
        shot(t.tab_session, 'bar-look-ahead.png')
        assert b.evaluate("document.getElementById('noAhead').checkVisibility()", session_id=s) is False
        # The first sign of copy protection, as ahead_hook.js reports it.
        t.ext(f"chrome.scripting.executeScript({{ target: {{ tabId: {first} }}, files: ['ahead_tap.js'] }}).then(() => 1)")
        t.page("window.postMessage({ __rubiyomiTap: { kind: 'protected' } }, '*')")
        popup_is(s, 'copy protection', home='running', label='Live')
        assert b.evaluate("document.getElementById('noAhead').checkVisibility() && document.getElementById('noAhead').innerText", session_id=s) == 'Copy-protected video: look-ahead is off.'
        shot(s, 'popup-protected.png')
        close_popup()

        # In another tab.
        t.base = other
        t.open()
        second, second_target = t.tab, t.target
        t.page("document.title = 'Second page'")
        s = open_popup(second_target)
        popup_is(s, 'another tab', home='elsewhere', label=None, line=None, site='one.test', title='First page', delay=False,
                 buttons=['Start subtitles here', 'Go to that tab', 'Stop subtitles'])
        assert badge(second) == '' and badge(first) == 'ON'
        shot(s, 'popup-other-tab.png')

        # That tab goes to another page of its site, then to a site Chrome says nothing about.
        fs = b.call('Target.attachToTarget', {'targetId': first_target, 'flatten': True})['sessionId']
        b.call('Page.navigate', {'url': base + '/next'}, session_id=fs)
        popup_is(s, 'another page of the site', site='one.test', title='Full screen test')
        wait(lambda: badge(first) == 'ON', 'the mark after another page')
        wait(lambda: b.evaluate("!!document.getElementById('cohere-live-sub-host')", session_id=fs), 'the subtitles on the next page')
        b.call('Page.navigate', {'url': other.replace('two', 'three') + '/'}, session_id=fs)
        popup_is(s, 'another site', home='elsewhere', site='', title='')
        wait(lambda: badge(first) == 'ON', 'the mark after another site')
        assert t.ext("chrome.tabCapture.getCapturedTabs().then((l) => l.some((x) => x.status === 'active'))"), 'the capture goes on'
        shot(s, 'popup-other-tab-unknown.png')

        # "Go to that tab". The popup opened there brings the subtitles back on the page.
        b.evaluate("setTimeout(() => document.getElementById('goBtn').click()), 0", session_id=s)
        wait(lambda: t.ext(f'chrome.tabs.get({first}).then((x) => x.active)'), 'the tab with the subtitles in front')
        wait(lambda: not any(f'{t.id}/popup.html' in x['url'] for x in t.targets()), 'the popup to close itself')
        there = "!!document.getElementById('cohere-live-sub-host')"
        assert not b.evaluate(there, session_id=fs), 'no access, no subtitles on the page'
        s = open_popup(first_target)
        popup_is(s, 'the new site', home='running', label='Live')
        assert b.evaluate(there, session_id=fs)
        close_popup()

        # "Start subtitles here" moves them. (Without a graphics card the engine then gives up.)
        t.ext(f'chrome.tabs.update({second}, {{ active: true }}).then(() => 1)')
        s = open_popup(second_target)
        popup_is(s, 'the second tab again', home='elsewhere', site='three.test')
        b.evaluate("document.getElementById('moveBtn').click()", session_id=s)
        wait(lambda: badge(first) == '' and badge(second) != '', 'the mark to move')
        assert ask({'type': 'GET_STATE'})['activeTabId'] == second
        assert b.evaluate("document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.cls-root').classList.contains('cls-hidden')", session_id=fs)
        ask({'type': 'STOP_CAPTURE'})
        wait(lambda: badge(second) == '', 'no mark after the stop')
        print('the popup in the tab with the subtitles, in another one, and after other pages and sites')
    finally:
        chrome.close()


class SlowModel(http.server.BaseHTTPRequestHandler):
    """The model's page, so slow that the download never ends."""
    loading = 0  # requests being answered

    def log_message(self, *a):
        pass

    def do_GET(self):
        a, b = (int(x) for x in self.headers['Range'].split('=')[1].split('-'))
        self.send_response(206)
        self.send_header('Content-Range', f'bytes {a}-{b}/{b + 1}')
        self.send_header('Content-Length', str(b - a + 1))
        self.end_headers()
        SlowModel.loading += 1
        try:
            for _ in range(a, b, 1000):
                self.wfile.write(bytes(1000))
                time.sleep(0.05)
        except OSError:
            pass  # the extension gave up
        finally:
            SlowModel.loading -= 1


def cancel_first_start():
    """The first start, with the popup left open while the model downloads: what it says, and one
    press on Cancel. Chrome's software WebGPU stands in for a graphics card."""
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), SlowModel)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    chrome = HeadlessChrome(extra_args=['--enable-unsafe-extension-debugging', '--window-size=1280,800', '--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader'])
    try:
        t = test_fullscreen.Bench(chrome, test_fullscreen.serve(), EXT_DIR)
        t.ext(f"chrome.storage.local.set({{ asrConfig: {{ lang: 'en', modelBaseUrl: 'http://127.0.0.1:{srv.server_address[1]}' }} }}).then(() => 1)")
        t.open()
        s = popup_in(t, t.target)
        ui = lambda js: t.b.evaluate(js, session_id=s)  # noqa: E731
        # The popup refuses WebGPU without a graphics card.
        t.b.call('Page.enable', session_id=s)
        t.b.call('Page.addScriptToEvaluateOnNewDocument', {'source': "Object.defineProperty(GPUAdapterInfo.prototype, 'isFallbackAdapter', { get: () => false })"}, session_id=s)
        t.b.call('Page.reload', session_id=s)
        wait(lambda: ui('document.body?.dataset.home') == 'ready', 'the button to start')
        ui("document.getElementById('startBtn').click()")
        wait(lambda: SlowModel.loading and ui('document.body?.dataset.home') == 'downloading', 'the download')
        note = ui("document.getElementById('downloadNote').innerText")
        assert note == 'This happens only once. Your subtitles will start automatically when it finishes.', note
        assert t.captured()
        ui("window.screens = []; new MutationObserver(() => screens.push(document.body.dataset.home)).observe(document.body, { attributes: true })")
        ui("document.getElementById('cancelBtn').click()")
        wait(lambda: ui('document.body?.dataset.home') == 'ready', 'the button to start, after one press on Cancel', 8)
        wait(lambda: not SlowModel.loading, 'the download to stop', 8)
        time.sleep(1)  # nothing comes back
        state = ui("chrome.runtime.sendMessage({ type: 'GET_STATE' }).then((r) => [r.state, r.activeTabId, r.error])")
        assert state == ['idle', None, None], state
        assert 'problem' not in ui('screens'), 'a cancelled start is no problem'
        assert ui('document.body?.dataset.home') == 'ready' and not SlowModel.loading and not t.captured()
        assert t.page("document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.cls-root').classList.contains('cls-hidden')")
        print('the first start: one press on Cancel ends the download and the start')
    finally:
        chrome.close()
        srv.shutdown()


def main():
    port = serve()
    base = f'http://127.0.0.1:{port}'
    chrome = HeadlessChrome(extra_args=['--enable-unsafe-extension-debugging', '--window-size=1280,800'])
    try:
        b = chrome.browser_cdp()
        ext_id = b.call('Extensions.loadUnpacked', {'path': EXT_DIR})['id']
        print('extension', ext_id)

        def attach(match):
            t = wait(lambda: next((t for t in b.call('Target.getTargets')['targetInfos'] if match(t)), None), 'target')
            return b.call('Target.attachToTarget', {'targetId': t['targetId'], 'flatten': True})['sessionId']

        sw = attach(lambda t: t['type'] == 'service_worker' and ext_id in t['url'])
        ev = lambda expr, s=sw: b.evaluate(expr, session_id=s)  # noqa: E731
        # A just-started worker may not have its extension APIs yet.
        wait(lambda: b.call('Runtime.evaluate', {'expression': "typeof chrome !== 'undefined' && !!chrome.storage", 'returnByValue': True}, session_id=sw).get('result', {}).get('value'), 'the extension worker')
        assert ev('chrome.runtime.getManifest().name') == 'Rubiyomi Live Subs'

        settings = {
            'parse': 'offline',
            'cards': 'anki',
            'anki': {'url': base, 'key': '', 'deck': '日本語', 'noteType': 'Vocab', 'wordField': 'Word', 'readingField': 'Reading', 'meaningField': 'Meaning', 'sentenceField': 'Sentence'},
        }
        ev(f"chrome.storage.local.set({{ asrConfig: {{ lang: 'ja' }}, wordsSettings: {json.dumps(settings)} }})")

        target = b.call('Target.createTarget', {'url': base + '/'})['targetId']
        page = b.call('Target.attachToTarget', {'targetId': target, 'flatten': True})['sessionId']
        b.call('Page.enable', session_id=page)
        b.call('Emulation.setDeviceMetricsOverride', {'width': 1280, 'height': 720, 'deviceScaleFactor': 1, 'mobile': False}, session_id=page)
        time.sleep(1)
        tab = ev(f"chrome.tabs.query({{}}).then(ts => ts.find(t => (t.url || t.pendingUrl || '').startsWith('{base}') || t.title === 'Captions test').id)")

        # As background.js does on Start, without the tab capture.
        ev(f"chrome.scripting.executeScript({{ target: {{ tabId: {tab} }}, files: ['japanese.js', 'words_ui.js', 'subs_cache.js', 'content.js'] }}).then(() => true)")
        ev("chrome.offscreen.createDocument({ url: 'offscreen.html', reasons: ['AUDIO_PLAYBACK'], justification: 'test' }).then(() => true)")
        t0 = time.time()
        warm = ev("chrome.runtime.sendMessage({ type: 'OFFSCREEN_WORDS_WARM' })")
        print('dictionary', warm['status']['state'], f'{time.time() - t0:.1f}s', warm['status'].get('version', {}).get('jmdict'))
        assert warm['status']['state'] == 'ready', warm
        t0 = time.time()
        warm2 = ev("chrome.runtime.sendMessage({ type: 'OFFSCREEN_WORDS_WARM' })")
        print('second load (same document)', f'{time.time() - t0:.2f}s')

        send = lambda msg: ev(f'chrome.tabs.sendMessage({tab}, {json.dumps(msg)}).then(() => true, () => true)')  # noqa: E731
        send({'type': 'OVERLAY_SHOW', 'state': 'running'})
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': LINE_1, 'isSpeech': False, 'latencyMs': 180})
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': False, 'committed': LINE_2[:8], 'partial': LINE_2[8:], 'isSpeech': True, 'latencyMs': 180})
        # The new line writes over the previous one, which fades underneath (harder where it is
        # already overwritten). Caught early in its fade.
        time.sleep(0.3)
        with open(os.path.join(OUT, 'live-overwrite.png'), 'wb') as f:
            f.write(base64.b64decode(b.call('Page.captureScreenshot', {'format': 'png'}, session_id=page)['data']))

        lines_js = """(() => {
          const r = document.getElementById('cohere-live-sub-host').shadowRoot;
          return [...r.querySelectorAll('.cls-line')].map(l => ({
            text: l.textContent,
            words: [...l.querySelectorAll('.rw-word')].map(s => [s.textContent, s.dataset.state || null]),
          }));
        })()"""
        pev = lambda expr: b.evaluate(expr, session_id=page)  # noqa: E731
        lines = wait(lambda: (lambda ls: ls if all(l['words'] for l in ls) and any(w[1] for l in ls for w in l['words']) else None)(pev(lines_js)), 'coloured words')
        for l in lines:
            print('line:', l['text'])
            print('  words:', ' '.join(f'{w}[{s}]' for w, s in l['words']))
        top = dict(lines[0]['words'])
        assert top.get('下人') == 'learning' and top.get('待っていた') == 'new' and top.get('雨') == 'known', top
        assert top.get('羅生門') == 'not-in-deck', top

        def click_word(text):
            rect = pev(f"""(() => {{
              const r = document.getElementById('cohere-live-sub-host').shadowRoot;
              const s = [...r.querySelectorAll('.rw-word')].find(s => s.textContent === {json.dumps(text)});
              const b = s.getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2];
            }})()""")
            click(*rect)

        def click(x, y):
            for kind in ('mouseMoved', 'mousePressed', 'mouseReleased'):
                b.call('Input.dispatchMouseEvent', {'type': kind, 'x': x, 'y': y, 'button': 'left', 'clickCount': 1}, session_id=page)

        def card(expr):
            return pev(f"(() => {{ const h = document.querySelector('.rubiyomi-word-card'); if (!h) return null; const c = h.shadowRoot.querySelector('.card'); return {expr}; }})()")

        def shot(name):
            data = b.call('Page.captureScreenshot', {'format': 'png'}, session_id=page)['data']
            path = os.path.join(OUT, name)
            with open(path, 'wb') as f:
                f.write(base64.b64decode(data))
            print('screenshot', path)

        click_word('待っていた')
        text = wait(lambda: card('c.innerText'), 'the word card')
        print('card:', text.replace('\n', ' | '))
        assert '待' in text and 'ま' in text and 'to wait' in text and 'New' in text, text
        shot('captions-card.png')

        # Its other face: Copy, Open on jpdb.io, Add, Suspend, the grades.
        pev("document.querySelector('.rubiyomi-word-card').shadowRoot.querySelector('.flip').click()")
        text = wait(lambda: card("c.querySelector('.grades') && c.innerText"), 'the options face')
        print('options:', text.replace('\n', ' | '))
        assert 'Open on jpdb.io' in text and 'Suspend' in text and 'Good' in text, text
        shot('captions-card-options.png')
        good = card("(() => { const b = [...c.querySelectorAll('.grade')].find(b => b.textContent === 'Good').getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; })()")
        click(*good)
        msg = wait(lambda: card("c.querySelector('.message')?.textContent"), 'the grade answer')
        print('after grade:', msg, '| anki calls:', anki_calls.count('answerCards'), 'answerCards')
        assert msg.startswith('Graded') and 'answerCards' in anki_calls, msg

        # A press elsewhere puts the card away.
        click(40, 40)
        wait(lambda: pev("!document.querySelector('.rubiyomi-word-card')"), 'the card to close')

        # Words on the way (as offscreen.js attaches them): the line is in colour on its first
        # frame (no white flash), with card states put on by the service worker.
        off = attach(lambda t: t['url'].endswith('/offscreen.html'))
        LINE_3 = '下人は雨やみを待っていた'
        pev("""(() => { window.__firstDraw = null; const r = document.getElementById('cohere-live-sub-host').shadowRoot;
            new MutationObserver(() => { if (window.__firstDraw) return; const l = [...r.querySelectorAll('.cls-line')].find(x => x.textContent.includes('下人は雨やみ'));
              if (l) window.__firstDraw = { words: l.querySelectorAll('.rw-word').length, states: [...l.querySelectorAll('.rw-word')].map(x => x.dataset.state || null) }; })
              .observe(r, { subtree: true, childList: true, characterData: true }); return true; })()""")
        ev(f"""import('./words_engine.js').then(m => m.parseOffline([{json.dumps(LINE_3)}])).then(r =>
            chrome.runtime.sendMessage({{ type: 'SUBTITLE_UPDATE', tabId: {tab}, isFinal: true, finalized: {json.dumps(LINE_3)}, isSpeech: false,
              words: {{ [{json.dumps(LINE_3)}]: r[0] }} }})).then(() => true)""", off)
        first = wait(lambda: pev('window.__firstDraw'), 'the first draw of the line')
        print('first frame of a line with its words:', first)
        assert first['words'] >= 3 and first['states'].count('learning') >= 1, first

        # English: plain subtitles, no words asked for.
        ev("chrome.storage.local.set({ asrConfig: { lang: 'en' } }).then(() => true)")
        send({'type': 'words-changed'})
        # Asked from an extension page (the service worker does not hear its own messages).
        off = attach(lambda t: t['url'].endswith('/offscreen.html'))
        parse = ev("chrome.runtime.sendMessage({ type: 'words-parse', texts: ['テスト'] })", off)
        assert not parse['ok'], parse
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': 'Hello there, this is a plain English line.', 'isSpeech': False})
        lines = wait(lambda: (lambda ls: ls if 'English' in ls[-1]['text'] else None)(pev(lines_js)), 'the English line')
        assert not any(l['words'] for l in lines if 'English' in l['text']), lines
        print('english line plain:', lines[-1]['text'])
        # Automatic: every line is treated by its own language. The messages come from the engine's
        # worker, as in a real session; the page also asks for the words of a line without them.
        ev("chrome.storage.local.set({ asrConfig: { lang: 'auto' } }).then(() => true)")
        send({'type': 'words-changed'})
        ev("""(() => {
            window.Worker = class extends Worker { constructor(...a) { super(...a); window.__engine = this; } };
            chrome.runtime.sendMessage = ((real) => (m, ...more) => { (window.__sent ??= []).push(m); return real.call(chrome.runtime, m, ...more); })(chrome.runtime.sendMessage);
            return true; })()""", off)
        ev("chrome.runtime.sendMessage({ type: 'OFFSCREEN_UPDATE_CONFIG', config: { lang: 'auto' } }).then(() => true)")
        ev("(chrome.runtime.sendMessage({ type: 'OFFSCREEN_CANCEL_DOWNLOAD' }), true)")
        wait(lambda: ev('!!window.__engine', off), 'the engine')
        engine = lambda m: ev(f"(window.__engine.onmessage({{ data: {json.dumps({'tabId': tab, **m})} }}), true)", off)  # noqa: E731
        ENGLISH = 'Hello again, in the same session.'
        for text, japanese in (('今天天气很好我们去公园散步吧', False), ('下人の羅生門', True), (ENGLISH, False), ('羅生門', True),
                               ('我们明天早上一起去学校学习', False), ('学校', False), ('雨やみを待っていた', True)):
            engine({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': text, 'isSpeech': False})
            line = wait(lambda: next((l for l in reversed(pev(lines_js)) if l['text'] == text), None), text)
            if japanese:
                line = wait(lambda: next((l for l in pev(lines_js) if l['text'] == text and l['words']), None), f'the words of {text} on Automatic')
                assert all(s for _, s in line['words']), line
            else:
                time.sleep(0.4)
                assert not any(l['words'] for l in pev(lines_js) if l['text'] == text), text
        click_word('待っていた')
        assert 'to wait' in wait(lambda: card('c.innerText'), 'the word card on Automatic')
        click(40, 40)
        wait(lambda: pev("!document.querySelector('.rubiyomi-word-card')"), 'the card to close')
        # Prepared ahead, both languages in one message.
        engine({'type': 'AHEAD_UPDATE', 'lines': [{'s': 1, 'e': 2, 'text': ENGLISH}, {'s': 2, 'e': 3, 'text': LINE_3}]})
        sent = wait(lambda: ev("window.__sent.find((m) => m.type === 'AHEAD_UPDATE')", off), 'the lines prepared ahead')
        assert list(sent.get('words', {})) == [LINE_3] and sent['words'][LINE_3], sent
        # A line without its words, as while the dictionary still loads.
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': False, 'committed': '老婆の', 'partial': '話を聞く', 'isSpeech': True})
        wait(lambda: any(l['text'].startswith('老婆の') and l['words'] for l in pev(lines_js)), 'the words that the page asks for')
        assert ev("chrome.storage.local.get('heardJapanese').then((r) => r.heardJapanese)"), 'the next start loads the dictionary at once'
        print('automatic: Japanese lines get their words, Chinese and English lines do not')

        # A finished line goes after 10 s, but not while the pointer is on it or on the card. The
        # pointer stands still here, so nothing but the timer is at work.
        shown = lambda: pev("(() => { const l = document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.cls-slot-bottom .cls-line'); return l.classList.contains('cls-empty') ? '' : l.textContent; })()")  # noqa: E731
        middle = "(() => { const r = %s.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()"
        on_line = lambda: pev(middle % "document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.cls-slot-bottom .cls-line')")  # noqa: E731
        say = lambda text: send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': text, 'isSpeech': False})  # noqa: E731

        def move(at):
            b.call('Input.dispatchMouseEvent', {'type': 'mouseMoved', 'x': at[0], 'y': at[1]}, session_id=page)
            return time.time()

        def gone(since, least, most, what):
            wait(lambda: not shown(), f'the line to go, {what}', timeout=most + 1, every=0.05)
            took = time.time() - since
            print(f'the line goes {took:.1f} s {what}')
            assert least <= took <= most, (what, took)

        say(LINE_3)
        move(on_line())
        time.sleep(11)
        assert shown() == LINE_3, 'pointer on the line'
        click(*pev(middle % "[...document.getElementById('cohere-live-sub-host').shadowRoot.querySelectorAll('.cls-slot-bottom .rw-word')].find((w) => w.textContent === '待っていた')"))
        wait(lambda: card('c.innerText'), 'the word card')
        move(pev(middle % "document.querySelector('.rubiyomi-word-card').shadowRoot.querySelector('.card')"))
        time.sleep(11)
        assert shown() == LINE_3 and card('true'), 'pointer on the card'
        gone(move((5, 5)), 10, 11.2, 'after the pointer left')
        assert card('true'), 'the card stays open'
        say(LINE_3)
        x, y = on_line()
        t0 = time.time()
        b.call('Input.dispatchTouchEvent', {'type': 'touchStart', 'touchPoints': [{'x': x, 'y': y}]}, session_id=page)
        b.call('Input.dispatchTouchEvent', {'type': 'touchEnd', 'touchPoints': []}, session_id=page)
        gone(t0, 9, 11, 'after a touch')
        # New speech replaces a line pointed at. The new line comes under the still pointer, and stays too.
        say(LINE_3)
        move(on_line())
        say(LINE_1)
        assert shown() == LINE_1, shown()
        time.sleep(11)
        assert shown() == LINE_1, 'a new line under a still pointer'
        move((5, 5))

        # The popup, back on Japanese: the language list and the word settings.
        ev("chrome.storage.local.set({ asrConfig: { lang: 'ja' } }).then(() => true)")
        popup = b.call('Target.createTarget', {'url': f'chrome-extension://{ext_id}/popup.html'})['targetId']
        ps = b.call('Target.attachToTarget', {'targetId': popup, 'flatten': True})['sessionId']
        b.call('Emulation.setDeviceMetricsOverride', {'width': 340, 'height': 600, 'deviceScaleFactor': 1, 'mobile': False}, session_id=ps)
        ui = lambda js: b.evaluate(js, session_id=ps)  # noqa: E731
        langs = wait(lambda: ui("document.getElementById('langSelect')?.options.length"), 'the language list')
        wait(lambda: ui("document.getElementById('wordsValue').textContent === 'Anki'"), 'the row of the flashcard app')
        ui("document.getElementById('toWords').click()")
        wait(lambda: ui("document.body.dataset.screen === 'words' && document.getElementById('ankiWordField').value === 'Word' && document.getElementById('ankiDeckSelect').options.length > 2"), 'the Anki fields')
        print('popup languages:', langs)
        ui("document.querySelector('#words .back').click()")
        ui("(() => { const l = document.getElementById('langSelect'); l.value = 'en'; l.dispatchEvent(new Event('change')); })()")
        assert ui("document.body.dataset.screen === 'home' && getComputedStyle(document.getElementById('toWords')).display === 'none'"), 'the words row is for Japanese only'
        ui("(() => { const l = document.getElementById('langSelect'); l.value = 'auto'; l.dispatchEvent(new Event('change')); })()")
        assert ui("getComputedStyle(document.getElementById('toWords')).display !== 'none'"), 'Automatic has the words row too'
        ui("(() => { const l = document.getElementById('langSelect'); l.value = 'ja'; l.dispatchEvent(new Event('change')); })()")
        # A switch under Settings saves.
        ui("document.getElementById('toSettings').click()")
        for want in (False, True):
            ui("document.getElementById('musicFilter').click()")
            time.sleep(0.3)
            assert ui("chrome.storage.local.get('asrConfig').then((r) => r.asrConfig.musicFilter)") is want
        # Without WebGPU on Linux: the button opens Chrome's page at the Vulkan setting. (This browser runs
        # without the graphics card. A page of Chrome's draws its settings inside shadow roots.)
        ui("document.querySelector('#settings .back').click()")
        if sys.platform == 'linux':
            assert ui("document.body.dataset.home") == 'linux'
            ui("document.querySelector('[data-flag=enable-vulkan]').click()")
            page = attach(lambda t: t['url'] == 'chrome://flags/#enable-vulkan')
            found = wait(lambda: b.evaluate(FLAG_JS % 'enable-vulkan', session_id=page), 'the Vulkan setting')
            assert found['seen'] and 'Enabled' in found['choices'], found
            print('opened the Vulkan setting', found)
            ui("document.getElementById('toCommand').click()")
            assert ui("document.body.dataset.screen === 'terminal' && document.getElementById('command').textContent.endsWith('--enable-features=Vulkan')")
            ui("document.querySelector('#terminal .back').click()")
            assert ui("document.body.dataset.screen") == 'home'
        # The speech engine now runs in its own worker: it must start and answer.
        probe = b.evaluate("chrome.runtime.sendMessage({ type: 'OFFSCREEN_CANCEL_DOWNLOAD' })", session_id=ps)
        assert isinstance(probe, dict) and probe.get('ok'), probe
        print('the engine worker answers')
        time.sleep(0.5)
        data = b.call('Page.captureScreenshot', {'format': 'png', 'captureBeyondViewport': True}, session_id=ps)['data']
        with open(os.path.join(OUT, 'popup.png'), 'wb') as f:
            f.write(base64.b64decode(data))
        print('screenshot', os.path.join(OUT, 'popup.png'))
    finally:
        chrome.close()
    tabs_and_sites()
    cancel_first_start()
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
