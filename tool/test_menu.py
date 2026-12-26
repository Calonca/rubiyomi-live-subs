#!/usr/bin/env python3
"""Runs the extension in a headless Chrome of its own (temporary profile) and checks the word
card on Japanese subtitles and the popup, end to end but for the speech model: caption lines are sent to the
tab as the engine sends them. A stand-in AnkiConnect answers for Anki.

Checks: the bundled dictionary unpacks and loads in the offscreen document; the words of the
captions are found offline and coloured by their Anki state; a click opens the word card; its
options face grades the card in Anki; English captions stay plain text.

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
        ev(f"chrome.scripting.executeScript({{ target: {{ tabId: {tab} }}, files: ['words_ui.js', 'subs_cache.js', 'content.js'] }}).then(() => true)")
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
        print('ALL CHECKS PASSED')
    finally:
        chrome.close()


if __name__ == '__main__':
    main()
